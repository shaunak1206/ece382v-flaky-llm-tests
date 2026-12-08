import hashlib
import re
from unittest import mock
from urllib.parse import quote_plus

import pytest
from Crypto.PublicKey import RSA

from verifone.verifone import Verifone

AGREEMENT = "AGR123"
SOFTWARE = "TestShop"
VERSION = "1.0"


@pytest.fixture(scope="module")
def rsa_key():
    return RSA.generate(1024)


def make_client(rsa_key, **kwargs):
    params = dict(
        agreement_code=AGREEMENT,
        RSA_private_key=rsa_key.export_key(),
        RSA_verifone_public_key=rsa_key.publickey().export_key(),
        software_name=SOFTWARE,
        version=VERSION,
    )
    params.update(kwargs)
    return Verifone(**params)


@pytest.fixture
def client(rsa_key):
    return make_client(rsa_key)


def sign_payload(client, payload):
    """Return a copy of payload with Verifone-style signatures added (as str)."""
    signed = dict(payload)
    signed["s-t-256-256_signature-one"] = client.generate_signature(payload, "SHA1").decode()
    signed["s-t-256-256_signature-two"] = client.generate_signature(payload, "SHA512").decode()
    return signed


def test_defaults_from_constructor(client):
    assert client._currency == "EUR"
    assert client.currency == "978"  # numeric ISO 4217 code for EUR
    assert client.test_mode == 0
    assert client._interface_version == "5"
    assert client._return_error_dict == 0


def test_check_currency_normalizes_case(client):
    assert client.check_currency("usd") == "USD"


@pytest.mark.parametrize("bad_currency", ["", "12", "EU1", "EURO"])
def test_check_currency_invalid_falls_back_to_default(client, bad_currency):
    assert client.check_currency(bad_currency) == "EUR"


def test_endpoints_production_and_test_mode(client):
    assert client.endpoint == "https://epayment1.point.fi/pw/serverinterface"
    assert client.endpoint2 == "https://epayment2.point.fi/pw/serverinterface"
    assert client.posturl1 == "https://epayment1.point.fi/pw/payment"
    assert client.posturl2 == "https://epayment2.point.fi/pw/payment"

    client.test_mode = 1
    assert client.endpoint == "https://epayment.test.point.fi/pw/serverinterface"
    assert client.endpoint2 == "https://epayment.test.point.fi/pw/serverinterface"
    assert client.posturl1 == "https://epayment.test.point.fi/pw/payment"
    assert client.posturl2 == "https://epayment.test.point.fi/pw/payment"


def test_test_mode_setter_accepts_0_1_and_none(client):
    client.test_mode = 1
    assert client.test_mode == 1
    client.test_mode = 0
    assert client.test_mode == 0
    client.test_mode = None
    assert client.test_mode == 0


def test_test_mode_setter_rejects_invalid_value(client):
    with pytest.raises(ValueError):
        client.test_mode = 2


def test_currency_property_returns_numeric_code(client):
    client._currency = "USD"
    assert client.currency == "840"


def test_currency_setter_normalizes_value(client):
    client.currency = "usd"
    assert client._currency == "USD"
    assert client.currency == "840"


@pytest.mark.parametrize("bad_currency", ["", "EU", "E1R"])
def test_currency_setter_rejects_invalid_value(client, bad_currency):
    with pytest.raises(ValueError):
        client.currency = bad_currency


@pytest.mark.parametrize("number, expected", [(1.23, 123), (100, 10000), (0.1, 10)])
def test_format_to_integer(client, number, expected):
    assert client.format_to_integer(number) == expected


def test_get_substring_truncates_and_converts(client):
    assert client.get_substring("abcdef", 3) == "abc"
    assert client.get_substring("abc", 30) == "abc"
    assert client.get_substring(12345, 3) == "123"


def test_get_plaintext_sorts_keys_and_terminates(client):
    plaintext = client.get_plaintext({"b": 1, "a": "x y"})
    assert plaintext == b"a=x y;b=1;"


def test_generate_token_matches_sha256(client):
    expected = hashlib.sha256(
        f"{AGREEMENT};ORD-1;2024-01-01 10:00:00".encode("utf-8")
    ).hexdigest()[:32].upper()
    assert client.generate_token("ORD-1", "2024-01-01 10:00:00") == expected


def test_parse_response_decodes_and_unquotes(client):
    parsed = client.parse_response(b"a=1&b=2018-08-03+06%3A59%3A52")
    assert parsed == {"a": "1", "b": "2018-08-03 06:59:52"}


def test_build_product_data_formats_values(client):
    items = [
        {
            "name": "A" * 40,
            "pieces": 2,
            "vat": 24,
            "amount_gross": 12.5,
            "unit_cost": 6.25,
        }
    ]
    result = client.build_product_data(items)
    assert result == {
        "s-t-1-30_bi-name-0": "A" * 30,
        "i-t-1-11_bi-unit-count-0": 2,
        "i-t-1-4_bi-vat-percentage-0": 2400,
        "i-t-1-4_bi-discount-percentage-0": 0,
        "l-t-1-20_bi-gross-amount-0": 1250,
        "l-t-1-20_bi-unit-cost-0": 625,
    }


def test_check_product_names_truncates_only_name_fields(client):
    data = {
        "s-t-1-30_bi-name-0": "B" * 35,
        "other-field": "C" * 35,
    }
    client.check_product_names(data)
    assert data["s-t-1-30_bi-name-0"] == "B" * 30
    assert data["other-field"] == "C" * 35


def test_generate_signature_rejects_unknown_type(client):
    with pytest.raises(ValueError, match="WrongSignatureType"):
        client.generate_signature({"a": "1"}, "MD5")


@pytest.mark.parametrize("signature_type", ["SHA1", "SHA512"])
def test_signature_roundtrip(client, signature_type):
    data = {"s-f-1-36_order-number": "ORD-1", "l-f-1-20_order-gross-amount": 100}
    signature = client.generate_signature(data, signature_type)

    assert isinstance(signature, bytes)
    assert signature == signature.upper()
    plaintext = client.get_plaintext(data)
    assert client.verify_signature(signature, signature_type, plaintext) is True

    tampered = client.get_plaintext({**data, "l-f-1-20_order-gross-amount": 999})
    assert client.verify_signature(signature, signature_type, tampered) is False


def test_verify_response_accepts_valid_and_rejects_tampered(client):
    payload = {"s-f-1-36_order-number": "ORD1", "l-t-1-20_transaction-number": "123"}
    response = sign_payload(client, payload)
    assert client.verify_response(response) is True

    tampered = dict(response)
    tampered["l-t-1-20_transaction-number"] = "999"
    with pytest.raises(ValueError, match="SignatureVerificationFailed"):
        client.verify_response(tampered)


def test_send_request_non_200_raises_connection_error(client):
    with mock.patch("verifone.verifone.requests.post") as post:
        post.return_value = mock.Mock(status_code=500, content=b"boom")
        with pytest.raises(ConnectionError):
            client.send_request({"s-f-1-30_operation": "is-available"})


def test_send_request_error_message_raises_by_default(client):
    content = b"s-f-1-30_error-message=Bad+data"
    with mock.patch("verifone.verifone.requests.post") as post:
        post.return_value = mock.Mock(status_code=200, content=content)
        with pytest.raises(ValueError, match="Bad data"):
            client.send_request({"s-f-1-30_operation": "is-available"})


def test_send_request_returns_error_dict_when_configured(rsa_key):
    client = make_client(rsa_key, return_error_dict=1)
    content = b"s-f-1-30_error-message=Bad+data"
    with mock.patch("verifone.verifone.requests.post") as post:
        post.return_value = mock.Mock(status_code=200, content=content)
        result = client.send_request({"s-f-1-30_operation": "is-available"})
    assert result == {"s-f-1-30_error-message": "Bad data"}


def test_send_request_returns_verified_response(client):
    payload = {"s-f-1-36_order-number": "ORD1", "l-t-1-20_transaction-number": "123"}
    signed = sign_payload(client, payload)
    content = "&".join(
        f"{key}={quote_plus(str(value))}" for key, value in signed.items()
    ).encode("utf-8")

    with mock.patch("verifone.verifone.requests.post") as post:
        post.return_value = mock.Mock(status_code=200, content=content)
        result = client.send_request({"s-f-1-30_operation": "is-available"})

    assert result["l-t-1-20_transaction-number"] == "123"
    assert result["s-f-1-36_order-number"] == "ORD1"
    assert "s-t-256-256_signature-one" in result


def test_posturl_falls_back_to_node2(client):
    responses = [mock.Mock(status_code=500), mock.Mock(status_code=200)]
    with mock.patch("verifone.verifone.requests.post", side_effect=responses):
        assert client.posturl == "https://epayment2.point.fi/pw/payment"
