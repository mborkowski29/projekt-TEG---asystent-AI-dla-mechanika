from unittest.mock import patch

import httpx
import pytest

from vin.vin_decoder import decode_vin


def test_invalid_vin_length():
    with patch("vin.vin_decoder.httpx.get") as mock_get:
        result = decode_vin("12345")

    assert "error" in result
    mock_get.assert_not_called()


@pytest.mark.parametrize("character", ["I", "O", "Q"])
def test_invalid_vin_characters(character):
    with patch("vin.vin_decoder.httpx.get") as mock_get:
        result = decode_vin("1HGCM82633A00435" + character)

    assert "error" in result
    mock_get.assert_not_called()


def test_valid_vin():
    with patch("vin.vin_decoder.httpx.get") as mock_get:
        mock_get.return_value.json.return_value = {
            "Results": [
                {
                    "Make": "HONDA",
                    "Model": "Accord",
                    "ModelYear": "2003"
                }
            ]
        }

        result = decode_vin("1HGCM82633A004352")

    assert result["VIN"] == "1HGCM82633A004352"
    assert result["Dane pojazdu"]["Marka"] == "HONDA"
    assert result["Dane pojazdu"]["Model"] == "Accord"
    assert result["Dane pojazdu"]["Rok modelowy"] == "2003"


def test_unrecognized_vin():
    with patch("vin.vin_decoder.httpx.get") as mock_get:
        mock_get.return_value.json.return_value = {
            "Results": [{}]
        }

        result = decode_vin("AAAAAAAAAAAAAAAAA")

    assert "error" in result


def test_vin_api_failure():
    with patch("vin.vin_decoder.httpx.get") as mock_get:
        mock_get.side_effect = httpx.ConnectError("Connection failed")

        result = decode_vin("1HGCM82633A004352")

    assert "error" in result