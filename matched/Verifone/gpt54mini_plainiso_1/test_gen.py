import pytest
from unittest.mock import Mock

from Crypto.PublicKey import RSA

import verifone.verifone as vfmod
from verifone.verifone import Verifone


@pytest.fixture
def rsa_keys():
    key = RSA.generate(1024)
    private_key = key.export_key()
    public_key = key.publickey().export_key()
    return private_key, public_key


@pytest.fixture
def client(rsa_keys):
    private_key, public_key = rsa_keys
    return Verifone(
        agreement_code="AGREEMENT123",
        RSA_private_key=private_key,
        RSA_verifone_public_key=public_key,
        software_name="ShopSoft",
        version="1.0",
        currency="EUR",
        interface_version="5",
        test_mode=1,
        return_error_dict=0,
    )


def test_init_uses_default_currency_when_invalid(client):
    assert client._currency == "EUR"
    assert client.currency == "978"


def test_currency_setter_accepts_lowercase_and_returns_numeric(client):
    client.currency = "usd"
    assert client._currency == "USD"
    assert client.currency == "840"


def test_currency_setter_rejects_empty_or_bad_length(client):
    with pytest.raises(ValueError):
        client.currency = ""
    with pytest.raises(ValueError):
        client.currency = "EURO"


def test_currency_setter_rejects_non_alpha(client):
    with pytest.raises(ValueError):
        client.currency = "E1R"


def test_test_mode_setter_accepts_zero_and_one(client):
    client.test_mode = 0
    assert client.test_mode == 0
    client.test_mode = 1
    assert client.test_mode == 1


def test_test_mode_setter_rejects_other_values(client):
    with pytest.raises(ValueError):
        client.test_mode = 2


def test_get_substring_and_format_to_integer(client):
    assert client.get_substring("abcdef", 3) == "abc"
    assert client.get_substring(12345, 10) == "12345"
    assert client.format_to_integer(1.23) == 123
    assert client.format_to_integer(1) == 100


def test_generate_token_is_deterministic_and_uppercase(client):
    token1 = client.generate_token("ORDER1", "2024-01-01 00:00:00")
    token2 = client.generate_token("ORDER1", "2024-01-01 00:00:00")
    assert token1 == token2
    assert len(token1) == 32
    assert token1 == token1.upper()


def test_get_plaintext_sorts_keys_and_formats_pairs(client):
    data = {"b": 2, "a": 1, "c": "x"}
    plaintext = client.get_plaintext(data)
    assert plaintext == b"a=1;b=2;c=x;"


def test_parse_response_decodes_plus_and_percent_encoding(client):
    content = b"a=hello+world&b=2018-08-03+06%3A59%3A52"
    result = client.parse_response(content)
    assert result == {"a": "hello world", "b": "2018-08-03 06:59:52"}


def test_build_product_data_uses_expected_keys(client):
    products = [
        {
            "name": "Long Product Name That Should Be Cut At Thirty Characters",
            "pieces": 2,
            "vat": 24,
            "discount": 5,
            "amount_net": 10.5,
            "amount_gross": 13.02,
            "unit_cost_gross": 6.51,
            "unit_cost": 5.25,
        }
    ]
    result = client.build_product_data(products)
    assert result["s-t-1-30_bi-name-0"] == "Long Product Name That Should B"
    assert result["i-t-1-11_bi-unit-count-0"] == 2
    assert result["i-t-1-4_bi-vat-percentage-0"] == 2400
    assert result["i-t-1-4_bi-discount-percentage-0"] == 500
    assert result["l-t-1-20_bi-net-amount-0"] == 1050
    assert result["l-t-1-20_bi-gross-amount-0"] == 1302
    assert result["l-t-1-20_bi-unit-gross-cost-0"] == 651
    assert result["l-t-1-20_bi-unit-cost-0"] == 525


def test_check_product_names_truncates_only_matching_keys(client):
    data = {
        "s-t-1-30_bi-name-0": "x" * 40,
        "other": "y" * 40,
    }
    client.check_product_names(data)
    assert data["s-t-1-30_bi-name-0"] == "x" * 30
    assert data["other"] == "y" * 40


def test_generate_signature_roundtrip_and_invalid_type(client):
    data = {"a": 1, "b": "two"}
    sig1 = client.generate_signature(data, "SHA1")
    sig2 = client.generate_signature(data, "SHA512")
    assert isinstance(sig1, bytes)
    assert isinstance(sig2, bytes)
    assert sig1 != sig2
    with pytest.raises(ValueError):
        client.generate_signature(data, "MD5")


def test_verify_response_accepts_valid_signatures(client):
    data = {"a": "1", "b": "2"}
    plaintext = client.get_plaintext(data)
    sign1 = client.generate_signature(data, "SHA1").decode()
    sign2 = client.generate_signature(data, "SHA512").decode()
    response = {
        "a": "1",
        "b": "2",
        "s-t-256-256_signature-one": sign1,
        "s-t-256-256_signature-two": sign2,
        "s-t-1-40_shop-receipt__phase": "ignored",
    }
    assert client.verify_response(response) is True


def test_verify_response_raises_on_bad_signature(client):
    response = {
        "a": "1",
        "b": "2",
        "s-t-256-256_signature-one": "00",
        "s-t-256-256_signature-two": "00",
    }
    with pytest.raises(ValueError, match="SignatureVerificationFailed"):
        client.verify_response(response)


def test_send_request_success(monkeypatch, client):
    def fake_get_endpoint_url():
        return "https://example.test/endpoint"

    def fake_generate_signature(data, signature_type):
        return b"AA"

    def fake_post(url, headers=None, data=None):
        assert url == "https://example.test/endpoint"
        assert headers == {"Content-Type": "application/x-www-form-urlencoded"}
        assert "s-t-256-256_signature-one" in data
        assert "s-t-256-256_signature-two" in data
        content = (
            b"a=1&b=2&"
            b"s-t-256-256_signature-one="
            b"AA&"
            b"s-t-256-256_signature-two="
            b"AA"
        )
        resp = Mock()
        resp.status_code = 200
        resp.content = content
        return resp

    monkeypatch.setattr(client, "get_endpoint_url", fake_get_endpoint_url)
    monkeypatch.setattr(client, "generate_signature", fake_generate_signature)
    monkeypatch.setattr(vfmod.requests, "post", fake_post)
    monkeypatch.setattr(client, "verify_response", lambda parsed: True)

    result = client.send_request({"a": "1", "b": "2"})
    assert result["a"] == "1"
    assert result["b"] == "2"


def test_send_request_raises_on_http_error(monkeypatch, client):
    monkeypatch.setattr(client, "get_endpoint_url", lambda: "https://example.test/endpoint")
    monkeypatch.setattr(client, "generate_signature", lambda data, signature_type: b"AA")

    def fake_post(url, headers=None, data=None):
        resp = Mock()
        resp.status_code = 500
        resp.content = b"server error"
        return resp

    monkeypatch.setattr(vfmod.requests, "post", fake_post)

    with pytest.raises(ConnectionError):
        client.send_request({"a": "1"})


def test_send_request_returns_error_dict_when_enabled(monkeypatch, rsa_keys):
    private_key, public_key = rsa_keys
    c = Verifone(
        agreement_code="AGREEMENT123",
        RSA_private_key=private_key,
        RSA_verifone_public_key=public_key,
        software_name="ShopSoft",
        version="1.0",
        currency="EUR",
        test_mode=1,
        return_error_dict=1,
    )
    monkeypatch.setattr(c, "get_endpoint_url", lambda: "https://example.test/endpoint")
    monkeypatch.setattr(c, "generate_signature", lambda data, signature_type: b"AA")

    def fake_post(url, headers=None, data=None):
        resp = Mock()
        resp.status_code = 200
        resp.content = b"s-f-1-30_error-message=Bad+Request"
        return resp

    monkeypatch.setattr(vfmod.requests, "post", fake_post)
    result = c.send_request({"a": "1"})
    assert result == {"s-f-1-30_error-message": "Bad Request"}
