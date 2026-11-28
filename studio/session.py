import hashlib
import hmac
import secrets
import time

COOKIE = "__Host-quicksub"
LIFETIME = 365 * 86400


def issue(password, now=None):
    expires = int(now if now is not None else time.time()) + LIFETIME
    payload = f"{expires}.{secrets.token_hex(16)}"
    signature = hmac.new(password.encode(), ("session1/" + payload).encode(), hashlib.sha256).hexdigest()
    return f"{payload}.{signature}"


def expires_at(value, password):
    try:
        expires, nonce, signature = value.split(".")
        if len(nonce) != 32 or len(signature) != 64 or not expires.isascii() or not expires.isdigit():
            return 0
        digest = hmac.new(
            password.encode(), f"session1/{expires}.{nonce}".encode(), hashlib.sha256
        ).hexdigest()
        return int(expires) if hmac.compare_digest(signature.encode(), digest.encode()) else 0
    except (ValueError, AttributeError):
        return 0


def remember(response, password):
    response.set_cookie(
        COOKIE, issue(password), max_age=LIFETIME, secure=True, httponly=True, samesite="lax", path="/"
    )
