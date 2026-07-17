"""Send simulated prediction traffic to a running Churn API.

Useful for demoing the monitoring stack end to end: populate the prediction log,
then watch /monitoring/stats and /monitoring/drift react. Pass --drift > 0 to
send a shifted population and trip drift detection.

Examples
--------
    # Normal traffic
    python scripts/generate_load.py --n 300

    # Drifted traffic (should light up /monitoring/drift)
    python scripts/generate_load.py --n 300 --drift 1.5 --url http://localhost:8000
"""

from __future__ import annotations

import argparse
import json
import urllib.error
import urllib.request

from churn_api.data import FEATURES, generate_customers


def send_prediction(url: str, payload: dict) -> dict:
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        f"{url}/predict",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8000", help="Base API URL")
    parser.add_argument("--n", type=int, default=200, help="Number of requests")
    parser.add_argument(
        "--drift",
        type=float,
        default=0.0,
        help="Distribution drift to inject (0 = same as training, 1.5 = strong shift)",
    )
    parser.add_argument("--seed", type=int, default=2024)
    args = parser.parse_args()

    df = generate_customers(n=args.n, seed=args.seed, drift=args.drift)[FEATURES]

    sent = churned = 0
    for _, row in df.iterrows():
        payload = row.to_dict()
        # Cast numpy scalars to native Python types for JSON serialization.
        payload = {
            k: (int(v) if k in ("num_support_tickets", "age") else v)
            for k, v in payload.items()
        }
        payload = {k: (float(v) if isinstance(v, float) else v) for k, v in payload.items()}
        try:
            result = send_prediction(args.url, payload)
        except urllib.error.URLError as exc:
            raise SystemExit(
                f"Request failed — is the API running at {args.url}? ({exc})"
            ) from exc
        sent += 1
        churned += int(result["churn"])

    print(f"Sent {sent} predictions to {args.url} (drift={args.drift})")
    print(f"Predicted churn: {churned}/{sent} ({churned / sent:.1%})")
    print("Now check:")
    print(f"  curl {args.url}/monitoring/stats")
    print(f"  curl {args.url}/monitoring/drift")


if __name__ == "__main__":
    main()
