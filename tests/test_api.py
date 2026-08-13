import sys
import os 

sys.path.insert(
    0,
    os.path.abspath(
        os.path.join(os.path.dirname(__file__),"..")
    )
)

from app import app

def test_home():
    client = app.test_client()

    response = client.get("/")

    assert response.status_code == 200


def test_prediction():
    client = app.test_client()

    response = client.post(
        "/predict",
        json={
            "study_hours": 7,

            "attendance": 90,

            "previous_score": 80

        }
    )
    assert response.status_code == 200

    result = response.get_json()

    assert "prediction" in result
