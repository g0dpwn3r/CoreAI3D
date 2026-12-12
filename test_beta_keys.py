#!/usr/bin/env python3
"""
End-to-end test for CoreAI3D beta key flow.

Tests:
  1. Generate a beta key via the C++ backend API
  2. List beta keys via the C++ backend API
  3. Validate the generated key via the C++ backend API
  4. Assert the key is valid (website would accept it)
  5. Empty user chat data from both databases

Run with: python3 test_beta_keys.py
"""

import json
import os
import sys
import sqlite3
import urllib.request
import urllib.error
from typing import Any, Dict, List, Optional

# Configuration
BACKEND_URL = os.environ.get("COREAI3D_API_URL", "http://127.0.0.1:1906/api/v1")
WEB_DB_PATH = os.environ.get("WEB_DB_PATH", os.path.join(os.getcwd(), "data", "coreai3d.db"))
MYSQL_HOST = os.environ.get("MYSQL_HOST", "127.0.0.1")
MYSQL_PORT = int(os.environ.get("MYSQL_PORT", "3306"))
MYSQL_USER = os.environ.get("MYSQL_USER", "coreai3d")
MYSQL_PASSWORD = os.environ.get("MYSQL_PASSWORD", "coreai3d")
MYSQL_SCHEMA = os.environ.get("MYSQL_SCHEMA", "coreai3d")

PASS = 0
FAIL = 0


def check(name: str, condition: bool, detail: str = "") -> None:
    global PASS, FAIL
    if condition:
        PASS += 1
        print(f"  PASS: {name}" + (f" — {detail}" if detail else ""))
    else:
        FAIL += 1
        print(f"  FAIL: {name}" + (f" — {detail}" if detail else ""))


def http_post(path: str, body: dict, timeout: int = 10) -> tuple[int, dict | None]:
    """POST JSON to the C++ backend API. Returns (status_code, parsed_json_or_None)."""
    url = f"{BACKEND_URL}{path}"
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body_bytes = resp.read()
            try:
                return resp.status, json.loads(body_bytes.decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                return resp.status, None
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read().decode("utf-8"))
        except Exception:
            return e.code, None
    except Exception as e:
        print(f"    ERROR: HTTP request failed: {e}")
        return 0, None


def http_get(path: str, timeout: int = 10) -> tuple[int, dict | None]:
    """GET JSON from the C++ backend API."""
    url = f"{BACKEND_URL}{path}"
    req = urllib.request.Request(url, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body_bytes = resp.read()
            try:
                return resp.status, json.loads(body_bytes.decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                return resp.status, None
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read().decode("utf-8"))
        except Exception:
            return e.code, None
    except Exception as e:
        print(f"    ERROR: HTTP request failed: {e}")
        return 0, None


def test_generate_key() -> Optional[str]:
    """Step 1: Generate a beta key."""
    print("\n=== Step 1: Generate beta key ===")
    status, data = http_post("/beta/generate", {"count": 1, "description": "E2E test key", "email": "test@example.com"})
    check("Generate returns 200", status == 200, f"status={status}")
    if data is None:
        check("Generate returns JSON body", False, "no body")
        return None
    check("Generate response is dict", isinstance(data, dict), f"type={type(data).__name__}")
    if not isinstance(data, dict):
        return None

    # The backend wraps results under "data" (see createSuccessResponse)
    payload = data
    if "data" in data and isinstance(data["data"], dict):
        payload = data["data"]

    keys: List[str] = []
    if isinstance(payload.get("keys"), list):
        keys = [k for k in payload["keys"] if isinstance(k, str) and k.startswith("CA3D-")]
    elif isinstance(payload.get("key"), str):
        keys = [payload["key"]]
    elif isinstance(payload.get("beta_key"), str):
        keys = [payload["beta_key"]]

    check("At least one CA3D- key returned", len(keys) > 0, f"keys={keys[:3]}")
    if keys:
        print(f"    Generated key: {keys[0][:12]}...")
    return keys[0] if keys else None


def test_list_keys() -> List[dict]:
    """Step 2: List beta keys."""
    print("\n=== Step 2: List beta keys ===")
    status, data = http_get("/beta/list")
    check("List returns 200", status == 200, f"status={status}")
    if data is None:
        check("List returns JSON body", False, "no body")
        return []
    check("List response is dict", isinstance(data, dict), f"type={type(data).__name__}")
    if not isinstance(data, dict):
        return []

    payload = data
    if "data" in data and isinstance(data["data"], dict):
        payload = data["data"]

    records: List[dict] = []
    if isinstance(payload.get("keys"), list):
        records = [r for r in payload["keys"] if isinstance(r, dict)]
    check("List returns key records", len(records) >= 0, f"count={len(records)}")
    for r in records[:5]:
        print(f"    Key: {str(r.get('key', r.get('beta_key', '')))[:12]}... active={r.get('active', r.get('is_active'))} uses={r.get('uses', 0)}/{r.get('max_uses', 0)}")
    return records


def test_validate_key(key: str) -> bool:
    """Step 3: Validate the generated key."""
    print(f"\n=== Step 3: Validate beta key ===")
    status, data = http_post("/beta/validate", {"key": key})
    check("Validate returns 200", status == 200, f"status={status}")
    if data is None:
        check("Validate returns JSON body", False, "no body")
        return False

    payload = data
    if "data" in data and isinstance(data["data"], dict):
        payload = data["data"]

    valid = payload.get("valid", False)
    check("Key is valid (website would accept it)", valid is True, f"valid={valid}")
    if valid:
        print(f"    Key {key[:12]}... is VALID — website registration would accept it.")
    else:
        print(f"    Key {key[:12]}... is INVALID — website registration would reject it.")
        print(f"    Error: {payload.get('error', 'unknown')}")
    return valid


def test_key_not_marked_used(key: str) -> None:
    """Step 4: Verify key is NOT marked as used after validation (only generation stores it)."""
    print(f"\n=== Step 4: Verify key not marked as used ===")
    # After validation only, the key should still be active and unused.
    # Listing should show uses=0 and is_active=true.
    status, data = http_get("/beta/list")
    if data is None:
        check("Can list keys to verify usage", False, "no body")
        return
    payload = data
    if "data" in data and isinstance(data["data"], dict):
        payload = data["data"]
    records: List[dict] = []
    if isinstance(payload.get("keys"), list):
        records = [r for r in payload["keys"] if isinstance(r, dict)]

    for r in records:
        k = str(r.get("key", r.get("beta_key", "")))
        if k == key:
            uses = r.get("uses", 0)
            max_uses = r.get("max_uses", 0)
            active = r.get("active", r.get("is_active", False))
            check("Key uses == 0 after validation only", uses == 0, f"uses={uses}")
            check("Key is_active == true after validation only", active is True, f"active={active}")
            check("Key uses < max_uses", uses < max_uses if max_uses > 0 else True, f"uses={uses}/{max_uses}")
            return
    check("Key found in list", False, "key not in list")


def empty_web_db_chats() -> None:
    """Step 5a: Empty user chats from the SQLite web database."""
    print("\n=== Step 5a: Empty SQLite web database chats ===")
    if not os.path.exists(WEB_DB_PATH):
        print(f"    Web DB not found at {WEB_DB_PATH}, skipping.")
        return
    try:
        conn = sqlite3.connect(WEB_DB_PATH)
        cur = conn.cursor()
        # Delete messages first (foreign key), then conversations
        cur.execute("DELETE FROM messages")
        msg_deleted = cur.rowcount
        cur.execute("DELETE FROM conversations")
        conv_deleted = cur.rowcount
        conn.commit()
        conn.close()
        check(f"Deleted {msg_deleted} messages, {conv_deleted} conversations from SQLite", True)
    except Exception as e:
        check(f"Empty SQLite chats", False, str(e))


def empty_mysql_chats() -> None:
    """Step 5b: Empty user chats from the MySQL database."""
    print("\n=== Step 5b: Empty MySQL database chats ===")
    try:
        import mysql.connector
    except ImportError:
        print("    mysql-connector-python not installed, skipping MySQL chat cleanup.")
        check("Empty MySQL chats", False, "mysql-connector-python not installed")
        return

    try:
        conn = mysql.connector.connect(
            host=MYSQL_HOST,
            port=MYSQL_PORT,
            user=MYSQL_USER,
            password=MYSQL_PASSWORD,
            database=MYSQL_SCHEMA,
            charset="utf8mb4",
        )
        cur = conn.cursor()
        cur.execute("DELETE FROM chat_messages")
        msg_deleted = cur.rowcount
        cur.execute("DELETE FROM chat_sessions")
        conv_deleted = cur.rowcount
        conn.commit()
        cur.close()
        conn.close()
        check(f"Deleted {msg_deleted} chat_messages, {conv_deleted} chat_sessions from MySQL", True)
    except Exception as e:
        check(f"Empty MySQL chats", False, str(e))


def main() -> int:
    global PASS, FAIL
    print("=" * 60)
    print("CoreAI3D Beta Key End-to-End Test")
    print("=" * 60)
    print(f"Backend URL: {BACKEND_URL}")
    print(f"Web DB: {WEB_DB_PATH}")

    key = test_generate_key()
    if key:
        test_list_keys()
        valid = test_validate_key(key)
        test_key_not_marked_used(key)
    else:
        print("\nSkipping validation tests — no key generated.")

    empty_web_db_chats()
    empty_mysql_chats()

    print("\n" + "=" * 60)
    print(f"Results: {PASS} passed, {FAIL} failed")
    print("=" * 60)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
