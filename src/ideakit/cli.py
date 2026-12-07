"""Command-line interface for IdeaKit."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import httpx
import typer
from rich.console import Console
from rich.table import Table

from ideakit import __version__
from ideakit.core.config import EndpointConfig, IdeaKitConfig
from ideakit.core.registry import list_methods, list_operators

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


async def probe_endpoint(
    role: str,
    endpoint: EndpointConfig,
    *,
    timeout: float = 5.0,
    http_client: httpx.AsyncClient | None = None,
) -> EndpointCheckResult:
    """Asynchronously probe an OpenAI-compatible or local vLLM endpoint via GET /models."""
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
        console.print("[yellow]No preset methods registered yet (scheduled for Milestone 2 & 3).[/yellow]")
        return
    table = Table(title="Registered IdeaKit Open-Source Methods")
    table.add_column("Method", style="cyan", no_wrap=True)
    table.add_column("Venue", style="green")
    table.add_column("Engine", style="magenta")
    table.add_column("Official Repo")
    for s in specs:
        table.add_row(s.name, s.venue, s.engine_type, s.official_repo)
    console.print(table)


if __name__ == "__main__":
    app()
