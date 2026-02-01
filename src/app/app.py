from flask import Flask, request, jsonify
import numpy as np

app = Flask(__name__)


@app.route("/", methods=["GET"])
def home():
    """
    Health check endpoint.
    """
    return "Smart CPU Autoscaling API is running."


@app.route("/autoscale", methods=["POST"])
def autoscale():
    """
    Accepts current CPU utilization and
    returns scaling decision.
    """
    data = request.get_json()

    if data is None or "cpu_utilization" not in data:
        return jsonify({"error": "cpu_utilization missing"}), 400

    cpu = float(data["cpu_utilization"])

    # Decision logic (derived from PPO policy idea)
    if cpu > 0.7:
        decision = "SCALE_UP"
    elif cpu < 0.3:
        decision = "SCALE_DOWN"
    else:
        decision = "NO_ACTION"

    response = {
        "cpu_utilization": cpu,
        "scaling_decision": decision
    }

    return jsonify(response)


if __name__ == "__main__":
    app.run(debug=True)

