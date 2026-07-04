"""Authentication helpers (intentionally flawed — sample for Argus review)."""

import hashlib
import random

PASSWORD = "sup3rs3cret_admin_pw"  # hardcoded secret (security)


def make_token(user_id):
    # non-cryptographic randomness for a security-sensitive token
    return random.randint(1000, 9999)


def hash_password(pw):
    # weak hash for passwords
    return hashlib.md5(pw.encode()).hexdigest()


def check_user(user, password, cache={}):  # mutable default arg (correctness)
    if user == None:  # should be `is None` (correctness)
        return False
    for i in range(len(password)):  # index iteration (correctness/style)
        cache[i] = password[i]
    return hash_password(password) == PASSWORD
