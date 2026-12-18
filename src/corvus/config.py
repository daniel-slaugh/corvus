import tomllib
from pathlib import Path


def load_config() -> dict:
    path = Path.home() / ".config/corvus/config.toml"
    try:
        with path.open("rb") as file:
            config = tomllib.load(file)
    except FileNotFoundError:
        return {}
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as error:
        raise ValueError(f"{path}: {error}") from error

    validate(config)
    return config


def validate(config: dict) -> None:
    def table(value, name, allowed=None):
        if not isinstance(value, dict):
            raise ValueError(f"{name} must be a TOML table")
        if allowed is not None:
            for key in value:
                if key not in allowed:
                    raise ValueError(f"Unknown setting '{key}' in {name}")
        return value

    def check_string(value, name):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a nonempty string")

    def check_context(section, name):
        files = section.get("context", [])
        if not isinstance(files, list):
            raise ValueError(f"{name}.context must be an array of paths")
        for filename in files:
            check_string(filename, f"{name}.context entry")

    table(config, "config.toml", {"defaults", "profiles", "workspaces"})
    defaults = table(config.get("defaults", {}), "defaults", {"model", "profile", "workspace", "project"})
    for key, value in defaults.items():
        check_string(value, f"defaults.{key}")

    profiles = table(config.get("profiles", {}), "profiles")
    for name, profile in profiles.items():
        table(profile, f"profiles.{name}", {"system"})
        check_string(profile.get("system"), f"profiles.{name}.system")

    workspaces = table(config.get("workspaces", {}), "workspaces")
    for name, workspace in workspaces.items():
        section = f"workspaces.{name}"
        table(workspace, section, {"root", "context", "projects"})
        check_string(workspace.get("root"), f"{section}.root")
        check_context(workspace, section)
        projects = table(workspace.get("projects", {}), f"{section}.projects")
        for project, settings in projects.items():
            label = f"{section}.projects.{project}"
            check_context(table(settings, label, {"context"}), label)


def resolve(args) -> tuple[str, Path | None, list[Path]]:
    config = {} if args.no_config else load_config()
    defaults = config.get("defaults", {})
    model = args.model or defaults.get("model", "qwen3:8b")
    profile = args.profile if args.profile is not None else defaults.get("profile")
    workspace = args.workspace if args.workspace is not None else defaults.get("workspace")
    project = args.project
    if project is None and workspace == defaults.get("workspace"):
        project = defaults.get("project")

    system = args.system
    if profile is not None:
        if profile not in config.get("profiles", {}):
            raise ValueError(f"Unknown profile '{profile}'")
        if system is None:
            system = Path(config["profiles"][profile]["system"])

    files = []
    if workspace is not None:
        if workspace not in config.get("workspaces", {}):
            raise ValueError(f"Unknown workspace '{workspace}'")
        settings = config["workspaces"][workspace]
        root = Path(settings["root"]).expanduser()
        configured = settings.get("context", [])
        if project is not None:
            if project not in settings.get("projects", {}):
                raise ValueError(f"Unknown project '{project}' in workspace '{workspace}'")
            configured = configured + settings["projects"][project].get("context", [])
        files.extend(root / Path(name).expanduser() for name in configured)
    elif project is not None:
        raise ValueError("--project requires a workspace")

    files.extend(path.expanduser() for path in args.context)
    unique = {}
    for path in files:
        unique.setdefault(path.resolve(), path)
    return model, system.expanduser() if system else None, list(unique.values())
