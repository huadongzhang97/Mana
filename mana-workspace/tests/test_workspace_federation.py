"""End-to-end callbacks using disposable identity providers and test keys."""

import base64
import json
import os
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit
from xml.etree import ElementTree
import zlib

from test_workspace_platform import PLATFORM


@unittest.skipUnless(PLATFORM, "install platform dependencies")
class FederationTests(unittest.TestCase):
    def client(self, subject, **options):
        from fastapi.testclient import TestClient
        from mana.platform.app import build

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        cfg = dict(
            origin="https://workspace.test",
            accounts={subject: {"tenant": "blue"}},
            tenants={"blue": {"url": "http://localhost:61711"}},
            embeddings={},
            **options,
        )
        client = TestClient(
            build(cfg, Path(tmp.name)), base_url=cfg["origin"], follow_redirects=False
        )
        self.addCleanup(client.close)
        return client

    def oauth(self, openid):
        from authlib.jose import JsonWebKey, jwt
        from cryptography.hazmat.primitives.asymmetric import rsa
        from cryptography.hazmat.primitives import serialization

        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        private = key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
        public = key.public_key().public_bytes(
            serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
        )

        class Idp(BaseHTTPRequestHandler):
            def send_json(self, obj):
                data = json.dumps(obj).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path == "/configuration":
                    self.send_json(
                        dict(
                            issuer=issuer,
                            authorization_endpoint=issuer + "/authorize",
                            token_endpoint=issuer + "/token",
                            jwks_uri=issuer + "/keys",
                            userinfo_endpoint=issuer + "/userinfo",
                        )
                    )
                elif self.path == "/keys":
                    self.send_json(
                        dict(
                            keys=[
                                JsonWebKey.import_key(public, {"kid": "test"}).as_dict()
                            ]
                        )
                    )
                elif self.path == "/userinfo":
                    self.send_json({"sub": "user-1"})
                else:
                    self.send_error(404)

            def do_POST(self):
                grant = parse_qs(
                    self.rfile.read(int(self.headers["Content-Length"])).decode()
                )
                if (
                    self.path != "/token"
                    or grant.get("code") != ["one-time"]
                    or not grant.get("code_verifier")
                ):
                    return self.send_error(400)
                token = dict(
                    access_token="fixture-only", token_type="Bearer", expires_in=3600
                )
                if openid:
                    now = int(time.time())
                    token["id_token"] = jwt.encode(
                        {"alg": "RS256", "kid": "test"},
                        dict(
                            iss=issuer,
                            sub="user-1",
                            aud="workspace",
                            iat=now,
                            exp=now + 60,
                            nonce=nonce,
                        ),
                        private,
                    ).decode()
                self.send_json(token)

            def log_message(self, *_):
                pass

        provider = ThreadingHTTPServer(("127.0.0.1", 0), Idp)
        thread = threading.Thread(target=provider.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(provider.server_close)
        self.addCleanup(provider.shutdown)
        issuer = "http://127.0.0.1:" + str(provider.server_port)
        with patch.dict(
            os.environ,
            {"MANA_FIXTURE_OIDC": "fixture-only", "NO_PROXY": "127.0.0.1,localhost"},
        ):
            client = self.client(
                "oidc:user-1",
                oidc=dict(
                    metadata_url=issuer + "/configuration",
                    client_id="workspace",
                    secret_env="MANA_FIXTURE_OIDC",
                    scope="openid profile" if openid else "profile",
                    userinfo_url=issuer + "/userinfo",
                ),
            )
            fields = parse_qs(
                urlsplit(client.get("/auth/login").headers["location"]).query
            )
            self.assertIn("code_challenge", fields)
            nonce = fields.get("nonce", [None])[0]
            r = client.get(
                "/auth/callback", params=dict(code="one-time", state=fields["state"][0])
            )
            self.assertEqual(r.status_code, 303, r.text)
            self.assertEqual(client.get("/api/me").json()["user"], "oidc:user-1")

    def test_signed_oidc(self):
        self.oauth(True)

    def test_oauth_userinfo(self):
        self.oauth(False)

    def test_ldap_bind(self):
        import ldap3

        server = ldap3.Server("fixture")
        store = ldap3.Connection(server, client_strategy=ldap3.MOCK_SYNC)
        dn = "uid=person,dc=example,dc=test"
        store.strategy.add_entry(
            dn, {"userPassword": "fixture-pass", "objectClass": "person", "sn": "One"}
        )
        actual = ldap3.Connection

        def connection(*args, user, password, **kwargs):
            return actual(
                server, user=user, password=password, client_strategy=ldap3.MOCK_SYNC
            )

        c = self.client(
            "ldap:person",
            ldap=dict(
                host="directory.example.test", bind_dn="uid={user},dc=example,dc=test"
            ),
        )
        with patch("ldap3.Connection", side_effect=connection):
            self.assertEqual(
                c.post(
                    "/auth/ldap", json=dict(username="person", password="wrong")
                ).status_code,
                401,
            )
            self.assertEqual(
                c.post(
                    "/auth/ldap", json=dict(username="person", password="fixture-pass")
                ).status_code,
                303,
            )
            self.assertEqual(c.get("/api/me").json()["tenant"], "blue")

    def test_signed_saml_post(self):
        try:
            from onelogin.saml2.utils import OneLogin_Saml2_Utils
        except ImportError:
            self.skipTest("install the saml extra")
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import rsa
        from cryptography.x509.oid import NameOID

        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        now = datetime.now(timezone.utc)
        name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "workspace-test")])
        cert = (
            x509.CertificateBuilder()
            .subject_name(name)
            .issuer_name(name)
            .public_key(key.public_key())
            .serial_number(1234)
            .not_valid_before(now - timedelta(days=1))
            .not_valid_after(now + timedelta(days=1))
            .sign(key, hashes.SHA256())
            .public_bytes(serialization.Encoding.PEM)
            .decode()
        )
        pem = key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        ).decode()
        acs = "https://workspace.test/auth/saml/callback"
        sp = "https://workspace.test/sp"
        idp = "https://identity.example.test/idp"
        c = self.client(
            "saml:person",
            saml=dict(
                sp=dict(entityId=sp, assertionConsumerService=dict(url=acs)),
                idp=dict(
                    entityId=idp,
                    singleSignOnService=dict(url=idp + "/login"),
                    x509cert=cert,
                ),
            ),
        )
        query = parse_qs(urlsplit(c.get("/auth/saml").headers["location"]).query)
        rid = ElementTree.fromstring(
            zlib.decompress(base64.b64decode(query["SAMLRequest"][0]), -15)
        ).attrib["ID"]

        def stamp(delta):
            return (now + timedelta(seconds=delta)).strftime("%Y-%m-%dT%H:%M:%SZ")

        assertion = f'''<saml:Assertion xmlns:saml="urn:oasis:names:tc:SAML:2.0:assertion" ID="_assertion" Version="2.0" IssueInstant="{stamp(0)}"><saml:Issuer>{idp}</saml:Issuer><saml:Subject><saml:NameID>person</saml:NameID><saml:SubjectConfirmation Method="urn:oasis:names:tc:SAML:2.0:cm:bearer"><saml:SubjectConfirmationData InResponseTo="{rid}" NotOnOrAfter="{stamp(120)}" Recipient="{acs}"/></saml:SubjectConfirmation></saml:Subject><saml:Conditions NotBefore="{stamp(-10)}" NotOnOrAfter="{stamp(120)}"><saml:AudienceRestriction><saml:Audience>{sp}</saml:Audience></saml:AudienceRestriction></saml:Conditions><saml:AuthnStatement AuthnInstant="{stamp(0)}"><saml:AuthnContext><saml:AuthnContextClassRef>urn:oasis:names:tc:SAML:2.0:ac:classes:Password</saml:AuthnContextClassRef></saml:AuthnContext></saml:AuthnStatement><saml:AttributeStatement><saml:Attribute Name="workspace"><saml:AttributeValue>blue</saml:AttributeValue></saml:Attribute></saml:AttributeStatement></saml:Assertion>'''
        signed = OneLogin_Saml2_Utils.add_sign(assertion, pem, cert).decode()
        signed = signed[signed.index("<saml:Assertion") :]
        message = f'''<samlp:Response xmlns:samlp="urn:oasis:names:tc:SAML:2.0:protocol" xmlns:saml="urn:oasis:names:tc:SAML:2.0:assertion" ID="_response" Version="2.0" IssueInstant="{stamp(0)}" Destination="{acs}" InResponseTo="{rid}"><saml:Issuer>{idp}</saml:Issuer><samlp:Status><samlp:StatusCode Value="urn:oasis:names:tc:SAML:2.0:status:Success"/></samlp:Status>{signed}</samlp:Response>'''
        body = dict(SAMLResponse=base64.b64encode(message.encode()).decode())
        self.assertEqual(c.post("/auth/saml/callback", data=body).status_code, 303)
        self.assertEqual(c.get("/api/me").json()["user"], "saml:person")
        self.assertEqual(c.post("/auth/saml/callback", data=body).status_code, 401)
