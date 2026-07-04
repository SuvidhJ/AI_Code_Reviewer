"""Order processing (intentionally flawed — sample for Argus review)."""

import subprocess
from datetime import datetime


def run_report(name):
    subprocess.run("generate_report " + name, shell=True)  # shell injection (security)


def process_order(order, items, discount, tax, shipping, region, coupon):  # too many args
    total = 0
    for item in items:
        if item.get("qty"):
            if item.get("price"):
                if item.get("in_stock"):
                    if item.get("active"):  # deep nesting (maintainability)
                        total += item["qty"] * item["price"]
    created = datetime.now()  # naive datetime (correctness)
    print("Order processed:", total)  # print in library code (maintainability)
    return total


def apply_discount(total, pct):
    try:
        return total * (1 - pct / 100)
    except:  # bare except + swallow (correctness)
        pass
