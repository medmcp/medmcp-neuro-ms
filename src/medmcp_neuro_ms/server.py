"""MCP server entrypoint for medmcp-neuro-ms (MS lesion segmentation: LST-AI, FLAMeS)."""

from importlib.resources import files as _pkg_files

from mcp.server.fastmcp import FastMCP

from medmcp_neuro_ms import __version__
from medmcp_neuro_ms.effects import tool_effect
from medmcp_neuro_ms.tools.batch import (
    lesion_batch_status,
    segment_ms_lesions_batch,
    stop_lesion_batch,
)
from medmcp_neuro_ms.tools.disability import ms_disability_events
from medmcp_neuro_ms.tools.flames import segment_ms_lesions_flair
from medmcp_neuro_ms.tools.segmentation import list_ms_lesion_regions, segment_ms_lesions

mcp = FastMCP("medmcp-neuro-ms")

# Report this stack's own version in the MCP handshake (serverInfo.version). FastMCP
# takes no version argument and otherwise reports the mcp library's version.
mcp._mcp_server.version = __version__  # pyright: ignore[reportPrivateUsage]

# Writes <flair stem>_label-lesion_desc-lstai_mask (+ _desc-lstai_dseg) beside the FLAIR
# and its stats CSVs to results/medmcp/neuro-ms/<case>/ (or all into output_dir), with
# sidecars; a re-run replaces its own outputs.
mcp.add_tool(segment_ms_lesions, **tool_effect("writes_new"))
mcp.add_tool(list_ms_lesion_regions, **tool_effect("read_only"))
# Writes <flair stem>_label-lesion_desc-flames_mask (+ _desc-hdbet when it skull-strips)
# beside the FLAIR and _flames_lesion-stats.csv to results/medmcp/neuro-ms/<case>/ (or
# all into output_dir), with sidecars. A re-run replaces its own outputs ("writes_new"
# covers re-creating them), only once the run has succeeded. Without the weights in the
# image (a local build) it may unpack a placed archive into
# .medmcp-workspace/models/flames (moved there from .medmcp/models/flames).
mcp.add_tool(segment_ms_lesions_flair, **tool_effect("writes_new"))
# Writes the per-subject CSV and its .json sidecar at output_path, by default to
# results/medmcp/neuro-ms/<visits folders>/<visits>_disability-events.csv (never over an
# existing file unless overwrite=True); runs R msprog with Rscript when cda=True.
mcp.add_tool(ms_disability_events, **tool_effect("writes_new"))
# A background job (medmcp-neuro-ms-job) writes <output_dir>/<case_id>/ (the masks and
# stats of the single-scan tools, qc.png, case.json) and <output_dir>/lesion_volumes.csv;
# a re-run redoes its own unfinished cases. Status reads files; stop ends the job.
mcp.add_tool(segment_ms_lesions_batch, **tool_effect("writes_new"))
mcp.add_tool(lesion_batch_status, **tool_effect("read_only"))
mcp.add_tool(stop_lesion_batch, **tool_effect("writes_new"))


def server_config() -> dict[str, object]:
    """Return MCP server metadata for autodiscovery by the local agent."""
    return {
        "name": "medmcp-neuro-ms",
        "command": "medmcp-neuro-ms",
        "skills_path": str(_pkg_files("medmcp_neuro_ms") / "skills"),
        # 3600, not 1800: the v2 annotation path adds a FastSurfer seg-only pass,
        # which on CPU can push a run past the old budget. Keep in sync with the
        # org.medmcp.stack label in the Dockerfile and the subprocess timeout in
        # tools/segmentation.py.
        "tool_timeout_sec": 3600.0,
    }


def main() -> None:
    """Launch the MCP server over stdio (JSON-RPC)."""
    mcp.run(transport="stdio")
