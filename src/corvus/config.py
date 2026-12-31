import os
import re
import tomllib
from dataclasses import replace
from pathlib import Path

from .privacy import POLICIES, Context, Privacy, strictest


def load_config() -> dict:
    path = Path(os.getenv("CORVUS_CONFIG") or "~/.config/corvus/config.toml").expanduser()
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

    def check_privacy(section, name):
        if "privacy" in section and section["privacy"] not in POLICIES:
            raise ValueError(f"{name}.privacy must be local, confirm, or unrestricted")

    table(config, "config.toml", {"defaults", "profiles", "workspaces", "providers"})
    providers = table(config.get("providers", {}), "providers")
    for name, options in providers.items():
        label = f"providers.{name}"
        allowed = {"enabled"}
        if name == "ollama":
            allowed.add("base_url")
        elif name == "openai":
            allowed.update({"api_key_env", "auth"})
        table(options, label, allowed)
        if not isinstance(options.get("enabled", True), bool):
            raise ValueError(f"{label}.enabled must be a boolean")
        if options.get("auth", "api_key") not in ("oauth", "api_key"):
            raise ValueError(f"{label}.auth must be oauth or api_key")
        if "api_key_env" in options:
            env = options["api_key_env"]
            if not isinstance(env, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", env):
                raise ValueError(f"{label}.api_key_env must be an environment variable name")
        if "base_url" in options:
            check_string(options["base_url"], f"{label}.base_url")

    defaults = table(config.get("defaults", {}), "defaults",
                     {"provider", "model", "profile", "workspace", "project"})
    for key, value in defaults.items():
        check_string(value, f"defaults.{key}")

    profiles = table(config.get("profiles", {}), "profiles")
    for name, profile in profiles.items():
        table(profile, f"profiles.{name}", {"system", "privacy"})
        check_privacy(profile, f"profiles.{name}")
        check_string(profile.get("system"), f"profiles.{name}.system")

    workspaces = table(config.get("workspaces", {}), "workspaces")
    for name, workspace in workspaces.items():
        section = f"workspaces.{name}"
        table(workspace, section, {"root", "context", "projects", "privacy"})
        check_privacy(workspace, section)
        check_string(workspace.get("root"), f"{section}.root")
        check_context(workspace, section)
        projects = table(workspace.get("projects", {}), f"{section}.projects")
        for project, settings in projects.items():
            label = f"{section}.projects.{project}"
            check_context(table(settings, label, {"context", "privacy"}), label)
            check_privacy(settings, label)


def file_policies(config: dict) -> dict[Path, Privacy]:
    """Keep the strongest declaration for files shared by multiple contexts."""
    policies: dict[Path, Privacy] = {}

    def add(path: Path, policy: Privacy) -> None:
        path = path.resolve()
        policies[path] = strictest(policies.get(path, "unrestricted"), policy)

    for profile in config.get("profiles", {}).values():
        add(Path(profile["system"]).expanduser(), profile.get("privacy", "local"))
    for workspace in config.get("workspaces", {}).values():
        root = Path(workspace["root"]).expanduser()
        policy = workspace.get("privacy", "local")
        for name in workspace.get("context", []):
            add(root / Path(name).expanduser(), policy)
        for project in workspace.get("projects", {}).values():
            for name in project.get("context", []):
                add(root / Path(name).expanduser(), strictest(policy, project.get("privacy", policy)))
    return policies


def apply_policy(context: Context, config: dict) -> Context:
    policies = [context.privacy]
    if context.workspace is not None:
        workspace = config.get("workspaces", {}).get(context.workspace, {})
        policies.append(workspace.get("privacy", "local"))
        if context.project is not None:
            project = workspace.get("projects", {}).get(context.project)
            policies.append(project.get("privacy", "unrestricted") if project is not None else "local")
    if context.profile is not None:
        profile = config.get("profiles", {}).get(context.profile, {})
        policies.append(profile.get("privacy", "local"))
    paths = list(context.files)
    if context.system_path is not None:
        paths.append(context.system_path)
    if paths and "local" not in policies:
        declared = file_policies(config)
        policies.extend(declared.get(path.resolve(), "local") for path in paths)
    return replace(context, privacy=strictest(*policies))


def resolve(args, config: dict) -> Context:
    defaults = config.get("defaults", {})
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
    privacy: Privacy = "unrestricted" if workspace is not None or profile is not None else "confirm"
    if args.system is not None or args.context:
        privacy = "local"
    context = Context(
        system.expanduser() if system else None, tuple(unique.values()), privacy,
        workspace, project, profile if args.system is None else None,
    )
    return apply_policy(context, config)
