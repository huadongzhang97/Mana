"""Authenticate against operator-configured identities; tenancy never comes from client headers."""

import hmac
import os
import secrets
import ssl
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPBearer
from fastapi.responses import PlainTextResponse, RedirectResponse
from pydantic import BaseModel, SecretStr
from starlette.middleware.sessions import SessionMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware


class Credentials(BaseModel):
    username: str
    password: SecretStr


def private_secret(path):
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        return Path(path).read_text().strip()
    value = secrets.token_urlsafe(40)
    with os.fdopen(fd, "w") as f:
        f.write(value)
    return value


def request_origin(scope, fallback):
    if scope.get("state", {}).get("mana_lan"):
        ip, port = scope["server"]
        return "http://" + (ip if port == 80 else f"{ip}:{port}")
    return fallback


def protect_local_origin(app, origin):
    parsed = urlsplit(origin)
    if parsed.hostname not in ("localhost", "127.0.0.1", "::1"):
        raise ValueError("personal mode requires loopback")

    @app.middleware("http")
    async def local_origin(request, call_next):
        expected = request_origin(request.scope, origin)
        if request.headers.get("host", "").lower() != urlsplit(expected).netloc.lower():
            return PlainTextResponse("Invalid workspace host", 400)
        # Browsers can send simple requests to loopback without a CORS preflight.
        if request.headers.get("origin", expected) != expected or (
            request.headers.get("sec-fetch-site", "none") not in ("same-origin", "none")
            and not (request.method == "GET" and request.url.path == "/")
        ):
            return PlainTextResponse("Cross-origin request rejected", 403)
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = "frame-ancestors 'none'"
        return response


def configure_local_access(app, cfg):
    """Grant the single local account access on the personal launcher's bound origin."""
    if not cfg.get("personal"):
        raise ValueError("keyless access requires a personal workspace")
    protect_local_origin(app, cfg["origin"])
    account = cfg["accounts"]["personal"]

    def identity(request: Request):
        principal = dict(user="personal", tenant=account["tenant"], admin=bool(account.get("admin")))
        request.state.principal = principal
        return principal

    @app.get("/auth/methods")
    def methods():
        return dict(oidc=False, ldap=False, saml=False)

    return identity


def configure(app, cfg, root, *, sharing=None, local_access=False):
    origin = cfg["origin"].rstrip("/")
    parsed = urlsplit(origin)
    if parsed.scheme != "https" and parsed.hostname not in (
        "localhost",
        "127.0.0.1",
        "::1",
    ):
        raise ValueError("public deployments require an HTTPS origin")
    secret = secrets.token_urlsafe(40) if local_access else private_secret(root / "session.key")
    if len(secret) < 32:
        raise ValueError("invalid session key")
    saml = cfg.get("saml")
    app.add_middleware(
        SessionMiddleware,
        secret_key=secret,
        https_only=parsed.scheme == "https",
        same_site="none" if saml else "lax",
        session_cookie="mana_platform",
        max_age=8 * 3600,
    )
    if cfg.get("personal"):
        protect_local_origin(app, origin)
    else:
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=[parsed.hostname])
    accounts = cfg["accounts"]
    keys = []
    for subject, account in accounts.items():
        if account["tenant"] not in cfg["tenants"]:
            raise ValueError("unknown account tenant")
        if account.get("token_env"):
            token = os.environ[account["token_env"]]
            if len(token) < 24 or any(
                hmac.compare_digest(token, key) for key, _ in keys
            ):
                raise ValueError("API keys must be distinct and at least 24 characters")
            keys.append((token, subject))
    if cfg.get("personal") and not local_access:
        key = private_secret(root / "access.key")
        if len(key) < 24:
            raise ValueError("personal access.key must contain at least 24 characters")
        keys.append((key, "personal"))

    bearer = HTTPBearer(auto_error=False)

    def identity(request: Request, credential=Depends(bearer)):
        lan = getattr(request.state, "mana_lan", False)
        if local_access and not lan:
            principal = dict(user="personal", tenant="personal", admin=True)
            request.state.principal = principal
            return principal
        subject = request.session.get("sub")
        allowed_keys = keys
        if lan:
            current = sharing.keys if sharing else {}
            allowed_keys = [(current["lan"], "personal")] if current.get("lan") else []
            request.state.lan_session_id = current.get("lan_session_id")
            if not allowed_keys or request.session.get("lan_id") != request.state.lan_session_id:
                subject = None
        if request.headers.get("authorization"):
            subject = None
            auth = request.headers["authorization"]
            for key, candidate in allowed_keys:
                if secrets.compare_digest(auth.encode(), ("Bearer " + key).encode()):
                    subject = candidate
        if subject not in accounts:
            raise HTTPException(401, "Sign in to this workspace")
        user = dict(
            user=subject,
            tenant=accounts[subject]["tenant"],
            admin=bool(accounts[subject].get("admin")),
        )
        request.state.principal = user
        return user

    def login(request, subject):
        if subject not in accounts:
            raise HTTPException(403, "No workspace assigned")
        request.session.clear()
        request.session["sub"] = subject
        request.state.principal = dict(user=subject, tenant=accounts[subject]["tenant"])
        return RedirectResponse("/", 303)

    @app.get("/auth/methods")
    def methods():
        return dict(
            oidc=bool(cfg.get("oidc")), ldap=bool(cfg.get("ldap")), saml=bool(saml)
        )

    @app.post("/auth/token")
    def token(request: Request):
        principal = identity(request)
        request.session.clear()
        request.session["sub"] = principal["user"]
        if getattr(request.state, "mana_lan", False):
            request.session["lan_id"] = request.state.lan_session_id
        return principal

    @app.post("/auth/logout")
    def logout(request: Request):
        request.session.clear()
        return {"ok": True}

    if cfg.get("oidc"):
        from authlib.integrations.starlette_client import OAuth

        opts = cfg["oidc"]
        oauth = OAuth()
        oauth.register(
            name="idp",
            client_id=opts["client_id"],
            client_secret=os.environ[opts["secret_env"]],
            server_metadata_url=opts["metadata_url"],
            client_kwargs={"scope": opts.get("scope", "openid profile")},
            code_challenge_method="S256",
        )

        from authlib.integrations.base_client.errors import OAuthError
        from fastapi.responses import JSONResponse

        @app.exception_handler(OAuthError)
        async def login_failed(request, exc):
            return JSONResponse(
                {"detail": "Identity provider could not authenticate the session"}, 401
            )

        @app.get("/auth/login")
        async def start(request: Request):
            return await oauth.idp.authorize_redirect(
                request, origin + "/auth/callback"
            )

        @app.get("/auth/callback")
        async def callback(request: Request):
            result = await oauth.idp.authorize_access_token(request)
            info = result.get("userinfo")
            if info is None and opts.get("userinfo_url"):
                response = await oauth.idp.get(opts["userinfo_url"], token=result)
                response.raise_for_status()
                info = response.json()
            if not info or not info.get(opts.get("subject_field", "sub")):
                raise HTTPException(401, "Identity provider did not return a subject")
            return login(request, "oidc:" + str(info[opts.get("subject_field", "sub")]))

    if cfg.get("ldap"):

        @app.post("/auth/ldap")
        def ldap(request: Request, body: Credentials):
            import ldap3
            from ldap3.utils.dn import escape_rdn

            opts = cfg["ldap"]
            subject = "ldap:" + body.username
            if not body.password.get_secret_value() or subject not in accounts:
                raise HTTPException(401, "Invalid credentials")
            tls = ldap3.Tls(
                validate=ssl.CERT_REQUIRED, ca_certs_file=opts.get("ca_file")
            )
            server = ldap3.Server(
                opts["host"],
                port=opts.get("port", 636),
                use_ssl=True,
                tls=tls,
                connect_timeout=8,
            )
            conn = ldap3.Connection(
                server,
                user=opts["bind_dn"].format(user=escape_rdn(body.username)),
                password=body.password.get_secret_value(),
                receive_timeout=8,
            )
            try:
                if not conn.bind():
                    raise HTTPException(401, "Invalid credentials")
            finally:
                conn.unbind()
            return login(request, subject)

    if saml:
        if parsed.scheme != "https":
            raise ValueError("SAML browser POST requires HTTPS")
        from onelogin.saml2.auth import OneLogin_Saml2_Auth

        def saml_client(path, post):
            settings = dict(saml, strict=True)
            settings["security"] = dict(
                settings.get("security", {}), wantAssertionsSigned=True
            )
            return OneLogin_Saml2_Auth(
                dict(
                    https="on",
                    http_host=parsed.netloc,
                    server_port=str(parsed.port or 443),
                    script_name=path,
                    get_data={},
                    post_data=post,
                ),
                settings,
            )

        @app.get("/auth/saml")
        def saml_start(request: Request):
            client = saml_client("/auth/saml", {})
            location = client.login(return_to=origin + "/")
            request.session["saml_request"] = client.get_last_request_id()
            return RedirectResponse(location)

        @app.post("/auth/saml/callback")
        async def saml_finish(request: Request):
            request_id = request.session.pop("saml_request", None)
            if not request_id:
                raise HTTPException(401, "Missing SAML request")
            client = saml_client("/auth/saml/callback", dict(await request.form()))
            client.process_response(request_id=request_id)
            if (
                client.get_errors()
                or not client.is_authenticated()
                or client.get_last_response_in_response_to() != request_id
            ):
                raise HTTPException(401, "Invalid SAML assertion")
            # Reject reuse even when the browser presents an old signed state cookie.
            store = app.state.store
            with store.db() as db:
                import sqlite3

                try:
                    db.execute(
                        "INSERT INTO objects VALUES('','used-saml',?,'{}')",
                        (request_id,),
                    )
                except sqlite3.IntegrityError:
                    raise HTTPException(401, "SAML response already used")
            return login(request, "saml:" + client.get_nameid())

    return identity
