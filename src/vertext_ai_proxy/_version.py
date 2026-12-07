from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import tomllib

PACKAGE_NAME = "vertext-ai-proxy"


def _resolve_version(module_file: Path | None = None) -> str:
    """Resolve package version, preferring pyproject.toml in editable/source checkouts."""
    resolved = (module_file or Path(__file__)).resolve()
    if len(resolved.parents) > 2:
        pyproject_path = resolved.parents[2] / "pyproject.toml"
        if pyproject_path.is_file():
            try:
                data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
                project = data.get("project")
                if (
                    isinstance(project, dict)
                    and project.get("name") == PACKAGE_NAME
                    and isinstance(project.get("version"), str)
                    and project["version"].strip()
                ):
                    return project["version"].strip()
            except Exception:
                pass

    try:
        return version(PACKAGE_NAME)
    except PackageNotFoundError:
        return "0.0.0.dev0"


__version__ = _resolve_version()
