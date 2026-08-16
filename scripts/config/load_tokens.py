"""Load API tokens from environment or .env file. NEVER hardcode tokens in source."""
import os
from pathlib import Path


def load_token(env_var: str, dotenv_path: Path = None) -> str | None:
    """Load token from environment variable, with .env fallback."""
    token = os.environ.get(env_var)
    if token and token not in ("put_your_token_here", ""):
        return token

    # Try .env file
    if dotenv_path is None:
        dotenv_path = Path(__file__).resolve().parent.parent.parent / "accounts" / ".env"
    if dotenv_path.exists():
        with open(dotenv_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.startswith(f"{env_var}="):
                    val = line.split("=", 1)[1].strip().strip('"').strip("'")
                    if val and val not in ("put_your_token_here", ""):
                        os.environ[env_var] = val
                        return val
    return None


def get_webcoos_token() -> str:
    token = load_token("WEBCOOS_API_TOKEN") or load_token("WEBCOOS_TOKEN")
    if not token:
        raise RuntimeError(
            "WEBCOOS_API_TOKEN not set. Register at https://app.webcoos.org/\n"
            "Then set: $env:WEBCOOS_API_TOKEN='your_token' (PowerShell)\n"
            "Or add to accounts/.env"
        )
    return token


def get_cds_key() -> str:
    key = load_token("CDSAPI_KEY")
    if not key:
        raise RuntimeError(
            "CDSAPI_KEY not set. Register at https://cds.climate.copernicus.eu/\n"
            "Then add key to accounts/.env"
        )
    return key
