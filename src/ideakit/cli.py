"""Command-line interface for IdeaKit."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

import httpx
import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

import ideakit
from ideakit import __version__
from ideakit.core.config import EndpointConfig, IdeaKitConfig
from ideakit.core.operator import (
    CritiqueOperator,
    EvolutionOperator,
    GroundingOperator,
    ProposerOperator,
    SelectorOperator,
)
from ideakit.core.registry import get_operator_cls, list_methods, list_operators
from ideakit.core.schema import CSResearchProposal, IdeaCard, IdeationResult
from ideakit.core.state import IdeationState, RuntimeResources

app = typer.Typer(
    name="ideakit",
    help="IdeaKit: Unified Training-Free, Open-Source AI/CS Research Idea Generation & Evaluation Toolkit.",
    no_args_is_help=True,
)
console = Console()


@dataclass(frozen=True)
class EndpointCheckResult:
    """Result of probing a single configured LLM or Embedding endpoint."""

    role: str
    provider: str
    model: str
    base_url: str
    status: str
    latency_ms: float | None
    detail: str
    ok: bool


def _build_models_url(base_url: str | None) -> str:
    base = (base_url or "https://api.openai.com/v1").rstrip("/")
    if base.endswith("/models"):
        return base
    return f"{base}/models"


def _is_local_url(url: str) -> bool:
    lowered = url.lower()
    return any(host in lowered for host in ("127.0.0.1", "localhost", "0.0.0.0", "[::1]"))


def _create_probe_client(url: str, timeout: float) -> httpx.AsyncClient:
    if _is_local_url(url):
        return httpx.AsyncClient(timeout=timeout, follow_redirects=True, trust_env=False)
    try:
        return httpx.AsyncClient(timeout=timeout, follow_redirects=True)
    except ImportError:
        return httpx.AsyncClient(timeout=timeout, follow_redirects=True, trust_env=False)


def _create_runtime(config: IdeaKitConfig) -> RuntimeResources:
    """Create RuntimeResources from IdeaKitConfig (central hook for CLI and offline tests)."""
    return RuntimeResources.from_config(config)


def _load_cli_config(config_path: Path | None, cutoff_date: str | None = None) -> IdeaKitConfig:
    cfg = IdeaKitConfig.from_yaml(config_path) if config_path is not None else IdeaKitConfig()
    if cutoff_date:
        lit = cfg.literature.model_copy(update={"cutoff_date": cutoff_date})
        cfg = cfg.model_copy(update={"literature": lit})
    return cfg


def _infer_operator_slot(op_name: str) -> str:
    cls = get_operator_cls(op_name)
    for base, label in (
        (GroundingOperator, "Grounding"),
        (ProposerOperator, "Proposer"),
        (CritiqueOperator, "Critique"),
        (EvolutionOperator, "Evolution"),
        (SelectorOperator, "Selector"),
    ):
        if issubclass(cls, base):
            return label
    mod = getattr(cls, "__module__", "")
    if "tree_qd_ops" in mod:
        return "Tree/QD"
    if "community_ops" in mod:
        return "Community"
    return "Custom"


def _load_items_from_json(path: Path) -> tuple[str, str, list[CSResearchProposal | IdeaCard]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "proposals" in raw:
        res = IdeationResult.model_validate(raw)
        items: list[CSResearchProposal | IdeaCard] = (
            list(res.proposals) if res.proposals else list(res.cards)
        )
        return res.topic, res.method, items
    if isinstance(raw, list):
        parsed: list[CSResearchProposal | IdeaCard] = []
        for entry in raw:
            if isinstance(entry, dict) and "formal_method_design" in entry:
                parsed.append(CSResearchProposal.model_validate(entry))
            elif isinstance(entry, dict):
                parsed.append(IdeaCard.model_validate(entry))
        return "", path.stem, parsed
    raise ValueError(f"Unsupported input JSON structure in {path}")


async def probe_endpoint(
    role: str,
    endpoint: EndpointConfig,
    *,
    timeout: float = 5.0,
    http_client: httpx.AsyncClient | None = None,
) -> EndpointCheckResult:
    """Asynchronously probe an OpenAI-compatible, local vLLM, or local_ngram endpoint."""
    if endpoint.provider == "local_ngram":
        return EndpointCheckResult(
            role=role,
            provider=endpoint.provider,
            model=endpoint.model,
            base_url="(in-process)",
            status="OK",
            latency_ms=0.0,
            detail="Pure-NumPy zero-VRAM local_ngram vectorizer ready",
            ok=True,
        )

    url = _build_models_url(endpoint.base_url)
    headers: dict[str, str] = {}
    api_key = endpoint.resolved_api_key()
    if api_key and api_key != "EMPTY":
        headers["Authorization"] = f"Bearer {api_key}"

    owns_client = http_client is None
    client = http_client or _create_probe_client(url, timeout)
    start = time.perf_counter()
    try:
        resp = await client.get(url, headers=headers)
        latency_ms = (time.perf_counter() - start) * 1000.0
        if resp.status_code == 200:
            model_ids: list[str] = []
            try:
                payload = resp.json()
                model_ids = [
                    str(item.get("id"))
                    for item in (payload.get("data") or [])
                    if isinstance(item, dict) and item.get("id")
                ]
            except (ValueError, KeyError, TypeError):
                model_ids = []
            if model_ids and endpoint.model not in model_ids:
                detail = f"Connected (served models: {', '.join(model_ids[:3])})"
            elif model_ids:
                detail = f"Model '{endpoint.model}' available"
            else:
                detail = "Endpoint reachable (HTTP 200)"
            return EndpointCheckResult(
                role=role,
                provider=endpoint.provider,
                model=endpoint.model,
                base_url=endpoint.base_url or "",
                status="OK",
                latency_ms=latency_ms,
                detail=detail,
                ok=True,
            )
        if resp.status_code in (401, 403):
            return EndpointCheckResult(
                role=role,
                provider=endpoint.provider,
                model=endpoint.model,
                base_url=endpoint.base_url or "",
                status="AUTH_ERROR",
                latency_ms=latency_ms,
                detail=f"HTTP {resp.status_code}: check API key / env var '{endpoint.api_key}'",
                ok=False,
            )
        return EndpointCheckResult(
            role=role,
            provider=endpoint.provider,
            model=endpoint.model,
            base_url=endpoint.base_url or "",
            status=f"HTTP_{resp.status_code}",
            latency_ms=latency_ms,
            detail=f"Unexpected HTTP {resp.status_code} from {url}",
            ok=False,
        )
    except httpx.TimeoutException:
        latency_ms = (time.perf_counter() - start) * 1000.0
        return EndpointCheckResult(
            role=role,
            provider=endpoint.provider,
            model=endpoint.model,
            base_url=endpoint.base_url or "",
            status="TIMEOUT",
            latency_ms=latency_ms,
            detail=f"Timed out after {timeout:.1f}s probing {url}",
            ok=False,
        )
    except httpx.HTTPError as exc:
        latency_ms = (time.perf_counter() - start) * 1000.0
        hint = (
            f"vLLM server not reachable at {endpoint.base_url}; start it before running methods."
            if endpoint.provider == "vllm"
            else f"Connection failed: {exc}"
        )
        return EndpointCheckResult(
            role=role,
            provider=endpoint.provider,
            model=endpoint.model,
            base_url=endpoint.base_url or "",
            status="UNREACHABLE",
            latency_ms=latency_ms,
            detail=hint,
            ok=False,
        )
    finally:
        if owns_client:
            await client.aclose()


async def check_configured_endpoints(
    config: IdeaKitConfig,
    *,
    timeout: float = 5.0,
    http_client: httpx.AsyncClient | None = None,
) -> list[EndpointCheckResult]:
    """Probe all active LLM roles and the embedding endpoint configured in `IdeaKitConfig`."""
    targets: list[tuple[str, EndpointConfig]] = [
        ("default_llm", config.routing.default_llm),
    ]
    if config.routing.cheap_llm is not None:
        targets.append(("cheap_llm", config.routing.cheap_llm))
    if config.routing.critic_llm is not None:
        targets.append(("critic_llm", config.routing.critic_llm))
    targets.append(("embedding", config.routing.embedding))

    return list(
        await asyncio.gather(
            *(
                probe_endpoint(role, ep, timeout=timeout, http_client=http_client)
                for role, ep in targets
            )
        )
    )


@app.command("info")
def info() -> None:
    """Display toolkit version and registered components summary."""
    console.print(f"[bold cyan]IdeaKit[/bold cyan] v{__version__}")
    console.print(f"Registered preset methods : {len(list_methods())}")
    console.print(f"Registered atomic operators: {len(list_operators())}")


@app.command("validate-config")
def validate_config(
    config: Annotated[
        Path,
        typer.Option(..., "--config", "-c", exists=True, readable=True, help="Path to YAML config."),
    ],
) -> None:
    """Validate a local vLLM or Cloud API YAML configuration file."""
    parsed = IdeaKitConfig.from_yaml(config)
    console.print(f"[bold green]Config valid:[/bold green] {config}")
    console.print(f"  Default LLM : {parsed.routing.default_llm.provider} / {parsed.routing.default_llm.model}")
    console.print(f"  Embedding   : {parsed.routing.embedding.provider} / {parsed.routing.embedding.model}")
    console.print(f"  Literature  : {', '.join(parsed.literature.sources)}")
    console.print(f"  Budget      : {parsed.budget.preset} (max_calls={parsed.budget.max_llm_calls})")


@app.command("check-endpoint")
def check_endpoint(
    config: Annotated[
        Path,
        typer.Option(..., "--config", "-c", exists=True, readable=True, help="Path to YAML config."),
    ],
    timeout: Annotated[
        float,
        typer.Option("--timeout", "-t", min=0.2, help="Per-endpoint probe timeout in seconds."),
    ] = 5.0,
) -> None:
    """Probe connectivity and readiness for configured LLM and Embedding endpoints."""
    parsed = IdeaKitConfig.from_yaml(config)
    results = asyncio.run(check_configured_endpoints(parsed, timeout=timeout))

    table = Table(title=f"Endpoint Connectivity Check ({config})")
    table.add_column("Role", style="cyan", no_wrap=True)
    table.add_column("Provider", style="magenta")
    table.add_column("Model", style="white")
    table.add_column("Base URL", style="blue")
    table.add_column("Status", no_wrap=True)
    table.add_column("Latency", justify="right")
    table.add_column("Details")

    for res in results:
        status_str = f"[green]{res.status}[/green]" if res.ok else f"[yellow]{res.status}[/yellow]"
        latency_str = f"{res.latency_ms:.1f} ms" if res.latency_ms is not None else "-"
        table.add_row(
            res.role,
            res.provider,
            res.model,
            res.base_url,
            status_str,
            latency_str,
            res.detail,
        )

    console.print(table)

    unreachable_vllm = [r for r in results if not r.ok and r.provider == "vllm"]
    if unreachable_vllm:
        console.print("\n[yellow]Local vLLM startup hints:[/yellow]")
        for r in unreachable_vllm:
            if r.role == "embedding":
                console.print(
                    f"  • Embedding ({r.model}): [dim]vllm serve {r.model} --task embed --port 8001[/dim]"
                )
            else:
                console.print(
                    f"  • {r.role} ({r.model}): [dim]vllm serve {r.model} --port 8000[/dim]"
                )


@app.command("methods")
def show_methods() -> None:
    """List all registered open-source ideation methods."""
    specs = list_methods()
    if not specs:
        console.print("[yellow]No preset methods registered yet.[/yellow]")
        return
    table = Table(title="Registered IdeaKit Open-Source Methods")
    table.add_column("Method", style="cyan", no_wrap=True)
    table.add_column("Venue", style="green")
    table.add_column("Engine", style="magenta")
    table.add_column("Official Repo")
    for s in specs:
        table.add_row(s.name, s.venue, s.engine_type, s.official_repo)
    console.print(table)


@app.command("operators")
def show_operators() -> None:
    """List all registered atomic ideation operators and their architectural slots."""
    names = list_operators()
    if not names:
        console.print("[yellow]No atomic operators registered yet.[/yellow]")
        return
    table = Table(title=f"Registered IdeaKit Atomic Operators ({len(names)})")
    table.add_column("#", justify="right", style="dim")
    table.add_column("Operator Name", style="cyan", no_wrap=True)
    table.add_column("Slot Category", style="magenta")
    table.add_column("Class", style="green")
    for idx, name in enumerate(names, start=1):
        cls = get_operator_cls(name)
        table.add_row(str(idx), name, _infer_operator_slot(name), cls.__name__)
    console.print(table)


@app.command("run")
def run_ideation(
    topic: Annotated[str, typer.Option(..., "--topic", "-t", help="Research topic prompt.")],
    method: Annotated[
        str,
        typer.Option("--method", "-m", help="Registered method name."),
    ] = "stanford_ideator",
    config: Annotated[
        Path | None,
        typer.Option("--config", "-c", exists=True, readable=True, help="Optional YAML config path."),
    ] = None,
    num_ideas: Annotated[int, typer.Option("--num-ideas", "-n", min=1, help="Number of proposals.")] = 4,
    vs: Annotated[
        bool,
        typer.Option("--vs/--no-vs", help="Enable ICML'26 Verbalized Sampling."),
    ] = False,
    cutoff_date: Annotated[
        str | None,
        typer.Option("--cutoff-date", help="Optional ISO date YYYY-MM-DD temporal firewall."),
    ] = None,
    save_traces: Annotated[
        bool,
        typer.Option("--save-traces/--no-save-traces", help="Include reasoning traces and graph/tree metadata in JSON output."),
    ] = False,
    quiet: Annotated[
        bool,
        typer.Option("--quiet", "-q", help="Suppress interactive status spinner and rich terminal panels."),
    ] = False,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional path to save IdeationResult JSON."),
    ] = None,
) -> None:
    """Generate structured AI/CS research proposals using a registered IdeaKit method."""
    cfg = _load_cli_config(config, cutoff_date=cutoff_date)

    async def _exec(on_step: Any | None = None) -> IdeationResult:
        rt = _create_runtime(cfg)
        try:
            return await ideakit.agenerate(
                topic,
                method=method,
                config=cfg,
                runtime=rt,
                num_ideas=num_ideas,
                use_verbalized_sampling=vs,
                on_step=on_step,
                include_traces=save_traces,
            )
        finally:
            await rt.aclose()

    if quiet:
        result = asyncio.run(_exec())
    else:
        with console.status(f"[bold cyan]Running '{method}'...[/bold cyan]") as status:
            def _on_step(step_name: str, st: IdeationState) -> None:
                status.update(
                    f"[bold cyan]{method}[/bold cyan] | step={step_name} | "
                    f"llm_calls={st.ledger.llm_calls} | tokens={st.ledger.total_tokens}"
                )

            result = asyncio.run(_exec(_on_step))

    if not quiet:
        console.print(
            Panel.fit(
                f"[bold cyan]Method:[/bold cyan] {result.method}\n"
                f"[bold cyan]Topic:[/bold cyan] {result.topic}\n"
                f"[bold cyan]Proposals:[/bold cyan] {len(result.proposals)} | "
                f"[bold cyan]Reasoning Traces:[/bold cyan] {result.reasoning_trace_count}\n"
                f"[bold cyan]Budget Ledger:[/bold cyan] {result.budget_summary}",
                title="IdeaKit Run Summary",
            )
        )
        for idx, prop in enumerate(result.proposals, start=1):
            method_preview = prop.formal_method_design[:220] + ("..." if len(prop.formal_method_design) > 220 else "")
            mvp_preview = prop.mvp_pilot_experiment[:200] + ("..." if len(prop.mvp_pilot_experiment) > 200 else "")
            console.print(
                Panel(
                    f"[bold]RQ:[/bold] {prop.research_question}\n"
                    f"[bold]Method:[/bold] {method_preview}\n"
                    f"[bold]MVP Pilot:[/bold] {mvp_preview}\n"
                    f"[bold]Compute Tier:[/bold] {prop.compute_tier}",
                    title=f"[{idx}] {prop.title}",
                    border_style="green",
                )
            )

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(result.model_dump_json(indent=2), encoding="utf-8")
        if not quiet:
            console.print(f"[bold green]Saved run result to:[/bold green] {output}")


@app.command("eval")
def eval_proposals(
    input_path: Annotated[
        Path,
        typer.Option(..., "--input", "-i", exists=True, readable=True, help="Proposals JSON from `ideakit run`."),
    ],
    config: Annotated[
        Path | None,
        typer.Option("--config", "-c", exists=True, readable=True, help="Optional YAML config path."),
    ] = None,
    mode: Annotated[
        Literal["innoeval", "treepopper", "all"],
        typer.Option("--mode", help="Evaluator mode: innoeval, treepopper, or all."),
    ] = "all",
    quality_threshold: Annotated[
        float,
        typer.Option("--quality-threshold", help="Minimum score threshold for MIS Yield."),
    ] = 6.5,
    quiet: Annotated[
        bool,
        typer.Option("--quiet", "-q", help="Suppress interactive status spinner and rich terminal tables."),
    ] = False,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional path to save evaluation report JSON."),
    ] = None,
) -> None:
    """Evaluate generated proposals with InnoEval, TreePopper, and Vendi/Yield metrics."""
    topic, _method, items = _load_items_from_json(input_path)
    cfg = _load_cli_config(config)

    async def _exec() -> dict[str, Any]:
        rt = _create_runtime(cfg)
        try:
            return await ideakit.aevaluate(
                items,
                topic=topic,
                mode=mode,
                quality_threshold=quality_threshold,
                config=cfg,
                runtime=rt,
            )
        finally:
            await rt.aclose()

    if quiet:
        report = asyncio.run(_exec())
    else:
        with console.status(f"[bold cyan]Evaluating {len(items)} proposals (mode={mode})...[/bold cyan]"):
            report = asyncio.run(_exec())

    inno_list = report.get("innoeval", [])
    popper_list = report.get("treepopper", [])
    set_metrics = report.get("set_metrics", {})

    if not quiet:
        if inno_list:
            t_inno = Table(title="InnoEval Multi-Perspective Calibration Scores (1-10)")
            t_inno.add_column("Title", style="cyan")
            t_inno.add_column("Novelty", justify="right")
            t_inno.add_column("Soundness", justify="right")
            t_inno.add_column("Feasibility", justify="right")
            t_inno.add_column("Significance", justify="right")
            t_inno.add_column("Clarity", justify="right")
            t_inno.add_column("Overall", justify="right", style="bold green")
            for r in inno_list:
                t_inno.add_row(
                    str(r["title"])[:45],
                    f"{r['novelty']:.2f}",
                    f"{r['soundness']:.2f}",
                    f"{r['feasibility']:.2f}",
                    f"{r['significance']:.2f}",
                    f"{r['clarity']:.2f}",
                    f"{r['overall_score']:.2f}",
                )
            console.print(t_inno)

        if popper_list:
            t_pop = Table(title="TreeReview + POPPER Execution-Gap Audit")
            t_pop.add_column("Title", style="cyan")
            t_pop.add_column("Falsification Risk", justify="right", style="yellow")
            t_pop.add_column("Execution Readiness", justify="right", style="green")
            t_pop.add_column("Fatal Flaws", justify="right")
            for r in popper_list:
                t_pop.add_row(
                    str(r["title"])[:45],
                    f"{r['falsification_risk_score']:.2f}",
                    f"{r['execution_readiness_score']:.2f}",
                    str(len(r.get("fatal_premise_flaws", []))),
                )
            console.print(t_pop)

        console.print(
            Panel.fit(
                f"[bold]Vendi Score:[/bold] {set_metrics.get('vendi_score', 0.0):.4f} | "
                f"[bold]Yield (MIS):[/bold] {set_metrics.get('yield_count', 0)}/{set_metrics.get('num_items', 0)} | "
                f"[bold]Intra-Set Distinctness:[/bold] {set_metrics.get('intra_set_distinctness', 0.0):.4f}",
                title="Set Quality-Diversity Metrics",
            )
        )

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        if not quiet:
            console.print(f"[bold green]Saved eval report to:[/bold green] {output}")


@app.command("arena")
def run_arena(
    topic: Annotated[str, typer.Option(..., "--topic", "-t", help="Research topic for arena matches.")],
    methods: Annotated[
        str | None,
        typer.Option("--methods", help="Comma-separated registered methods (e.g. vanilla,stanford_ideator,nova)."),
    ] = None,
    inputs: Annotated[
        str | None,
        typer.Option("--inputs", help="Comma-separated JSON files exported by `ideakit run`."),
    ] = None,
    config: Annotated[
        Path | None,
        typer.Option("--config", "-c", exists=True, readable=True, help="Optional YAML config path."),
    ] = None,
    num_ideas: Annotated[int, typer.Option("--num-ideas", "-n", min=1, help="Proposals per method.")] = 2,
    quiet: Annotated[
        bool,
        typer.Option("--quiet", "-q", help="Suppress interactive status spinner and rich terminal tables."),
    ] = False,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional path to save ArenaLeaderboard JSON."),
    ] = None,
) -> None:
    """Run style-debiased double-blind Bradley-Terry Elo arena across ideation methods."""
    if (methods is None) == (inputs is None):
        raise typer.BadParameter("Provide exactly one of `--methods` or `--inputs`.")

    cfg = _load_cli_config(config)
    method_list = [m.strip() for m in methods.split(",") if m.strip()] if methods else None
    submissions: dict[str, list[CSResearchProposal | IdeaCard]] | None = None
    if inputs:
        submissions = {}
        for raw_p in inputs.split(","):
            p = Path(raw_p.strip())
            if not p.exists():
                raise typer.BadParameter(f"Input file not found: {p}")
            _t, m_label, loaded_items = _load_items_from_json(p)
            key = m_label if m_label not in submissions else f"{m_label}_{p.stem}"
            submissions[key] = loaded_items

    async def _exec() -> Any:
        rt = _create_runtime(cfg)
        try:
            return await ideakit.aarena(
                topic,
                submissions=submissions,
                methods=method_list,
                num_ideas=num_ideas,
                config=cfg,
                runtime=rt,
            )
        finally:
            await rt.aclose()

    if quiet:
        board = asyncio.run(_exec())
    else:
        with console.status("[bold cyan]Running double-blind IdeationArena matches...[/bold cyan]"):
            board = asyncio.run(_exec())

    if not quiet:
        table = Table(title=f"IdeaKit Double-Blind Arena Leaderboard ({board.total_matches} matches)")
        table.add_column("Rank", justify="right", style="dim")
        table.add_column("Method", style="cyan", no_wrap=True)
        table.add_column("Overall Elo", justify="right", style="bold green")
        table.add_column("W-D-L", justify="center")
        table.add_column("Win Rate", justify="right")
        table.add_column("Vendi", justify="right")
        table.add_column("Yield", justify="right")

        for rank, entry in enumerate(board.entries, start=1):
            sm = entry.set_metrics
            table.add_row(
                str(rank),
                entry.method,
                f"{entry.overall_elo:.2f}",
                f"{entry.wins}-{entry.draws}-{entry.losses}",
                f"{entry.win_rate * 100:.1f}%",
                f"{sm.vendi_score:.2f}" if sm else "-",
                str(sm.yield_count) if sm else "-",
            )
        console.print(table)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(board.model_dump_json(indent=2), encoding="utf-8")
        if not quiet:
            console.print(f"[bold green]Saved arena leaderboard to:[/bold green] {output}")


if __name__ == "__main__":
    app()
