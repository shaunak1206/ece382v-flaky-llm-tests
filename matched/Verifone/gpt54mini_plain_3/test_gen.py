import pytest
from datetime import datetime

import verifone.verifone as vfmod
from verifone.verifone import Verifone
from Crypto.PublicKey import RSA


@pytest.fixture
def rsa_keys():
    key = RSA.generate(1024)
    private_pem = key.export_key()
    public_pem = key.publickey().export_key()
    return private_pem, public_pem


@pytest.fixture
def client(rsa_keys):
    private_pem, public_pem = rsa_keys
    return Verifone(
        agreement_code="AGREEMENT123",
        RSA_private_key=private_pem,
        RSA_verifone_public_key=public_pem,
        software_name="ShopSoft",
        version="1.0",
        currency="EUR",
        interface_version="5",
        test_mode=1,
    )


def test_check_currency_uses_default_for_invalid_format(rsa_keys):
    private_pem, public_pem = rsa_keys
    v = Verifone("A", private_pem, public_pem, "S", "1", currency="12", test_mode=1)
    assert v._currency == "EUR"


def test_currency_property_returns_numeric_code(client):
    assert client.currency == "978"


def test_currency_setter_accepts_lowercase_and_normalizes(client):
    client.currency = "usd"
    assert client._currency == "USD"
    assert client.currency == "840"


def test_currency_setter_rejects_invalid_length(client):
    with pytest.raises(ValueError, match="length of the currency code is not 3"):
        client.currency = "EU"


def test_test_mode_setter_accepts_zero_and_one(client):
    client.test_mode = 0
    assert client.test_mode == 0
    client.test_mode = 1
    assert client.test_mode == 1


def test_test_mode_setter_rejects_other_values(client):
    with pytest.raises(ValueError, match="Test mode can be 1 or 0"):
        client.test_mode = 2


def test_endpoints_and_posturls_depend_on_mode(client, rsa_keys):
    private_pem, public_pem = rsa_keys
    prod = Verifone("A", private_pem, public_pem, "S", "1", currency="EUR", test_mode=0)
    assert client.endpoint == "https://epayment.test.point.fi/pw/serverinterface"
    assert client.endpoint2 == "https://epayment.test.point.fi/pw/serverinterface"
    assert client.posturl1 == "https://epayment.test.point.fi/pw/payment"
    assert client.posturl2 == "https://epayment.test.point.fi/pw/payment"
    assert prod.endpoint == "https://epayment1.point.fi/pw/serverinterface"
    assert prod.endpoint2 == "https://epayment2.point.fi/pw/serverinterface"
    assert prod.posturl1 == "https://epayment1.point.fi/pw/payment"
    assert prod.posturl2 == "https://epayment2.point.fi/pw/payment"


def test_posturl_falls_back_to_second_node(monkeypatch, rsa_keys):
    private_pem, public_pem = rsa_keys
    prod = Verifone("A", private_pem, public_pem, "S", "1", currency="EUR", test_mode=0)

    calls = []

    class Resp:
        def __init__(self, status_code):
            self.status_code = status_code

    def fake_post(url, *args, **kwargs):
        calls.append(url)
        return Resp(500 if len(calls) == 1 else 200)

    monkeypatch.setattr(vfmod.requests, "post", fake_post)
    assert prod.posturl == "https://epayment2.point.fi/pw/payment"
    assert calls == ["https://epayment1.point.fi/pw/payment", "https://epayment2.point.fi/pw/payment"]


def test_get_substring_and_format_to_integer(client):
    assert client.get_substring("abcdef", 3) == "abc"
    assert client.get_substring(12345, 10) == "12345"
    assert client.format_to_integer(1.234) == 123
    assert client.format_to_integer(0) == 0


def test_generate_token_is_deterministic_and_32_chars(client):
    token1 = client.generate_token("ORDER1", "2024-01-01 00:00:00")
    token2 = client.generate_token("ORDER1", "2024-01-01 00:00:00")
    assert token1 == token2
    assert len(token1) == 32
    assert token1 == token1.upper()


def test_parse_response_decodes_plus_and_percent(client):
    content = b"a=hello+world&b=2018-08-03+06%3A59%3A52"
    parsed = client.parse_response(content)
    assert parsed == {"a": "hello world", "b": "2018-08-03 06:59:52"}


def test_build_product_data_formats_fields(client):
    data = [
        {
            "name": "Product Name That Is Very Long Indeed",
            "pieces": 2,
            "vat": 24,
            "discount": 5,
            "amount_net": 10.5,
            "amount_gross": 13.02,
            "unit_cost_gross": 6.51,
            "unit_cost": 5.25,
        }
    ]
    result = client.build_product_data(data)
    assert result["s-t-1-30_bi-name-0"] == "Product Name That Is Very Long "
    assert result["i-t-1-11_bi-unit-count-0"] == 2
    assert result["i-t-1-4_bi-vat-percentage-0"] == 2400
    assert result["i-t-1-4_bi-discount-percentage-0"] == 500
    assert result["l-t-1-20_bi-net-amount-0"] == 1050
    assert result["l-t-1-20_bi-gross-amount-0"] == 1302
    assert result["l-t-1-20_bi-unit-gross-cost-0"] == 651
    assert result["l-t-1-20_bi-unit-cost-0"] == 525


def test_generate_signature_and_verify_signature_roundtrip(client):
    data = {"b": "2", "a": "1"}
    plaintext = client.get_plaintext(data)
    sig1 = client.generate_signature(data, "SHA1")
    sig2 = client.generate_signature(data, "SHA512")
    assert isinstance(sig1, bytes)
    assert isinstance(sig2, bytes)
    assert client.verify_signature(sig1, "SHA1", plaintext) is True
    assert client.verify_signature(sig2, "SHA512", plaintext) is True


def test_generate_signature_rejects_unknown_type(client):
    with pytest.raises(ValueError, match="WrongSignatureType"):
        client.generate_signature({"a": 1}, "MD5")


def test_verify_response_removes_auxiliary_keys(client):
    data = {"field": "value"}
    plaintext = client.get_plaintext(data)
    sig1 = client.generate_signature(data, "SHA1")
    sig2 = client.generate_signature(data, "SHA512")
    parsed = {
        "field": "value",
        "s-t-256-256_signature-one": sig1,
        "s-t-256-256_signature-two": sig2,
        "s-t-1-40_shop-receipt__phase": "x",
        "s-t-1-40_shop-order__phase": "y",
        "s-t-1-40_submit": "z",
    }
    assert client.verify_response(parsed) is True


def test_send_request_parses_and_verifies_success(monkeypatch, client):
    captured = {}

    class Resp:
        status_code = 200
        content = b""

    def fake_get_endpoint_url():
        return "https://example.test"

    def fake_post(url, headers=None, data=None):
        captured["url"] = url
        captured["headers"] = headers
        captured["data"] = data
        body = {"answer": "ok"}
        plaintext = client.get_plaintext(body)
        body["s-t-256-256_signature-one"] = client.generate_signature(body, "SHA1")
        body["s-t-256-256_signature-two"] = client.generate_signature(body, "SHA512")
        Resp.content = (
            b"answer=ok&s-t-256-256_signature-one=" + body["s-t-256-256_signature-one"] +
            b"&s-t-256-256_signature-two=" + body["s-t-256-256_signature-two"]
        )
        return Resp()

    monkeypatch.setattr(client, "get_endpoint_url", fake_get_endpoint_url)
    monkeypatch.setattr(vfmod.requests, "post", fake_post)

    result = client.send_request({"foo": "bar"})
    assert result["answer"] == "ok"
    assert captured["url"] == "https://example.test"
    assert captured["headers"]["Content-Type"] == "application/x-www-form-urlencoded"
    assert captured["data"]["foo"] == "bar"
    assert "l-f-1-20_request-id" in captured["data"]
    assert "s-t-256-256_signature-one" in captured["data"]


def test_send_request_raises_on_http_error(monkeypatch, client):
    class Resp:
        status_code = 500
        content = b"server error"

    monkeypatch.setattr(client, "get_endpoint_url", lambda: "https://example.test")
    monkeypatch.setattr(vfmod.requests, "post", lambda *args, **kwargs: Resp())

    with pytest.raises(ConnectionError, match="server error"):
        client.send_request({"foo": "bar"})


def test_send_request_returns_error_dict_when_enabled(monkeypatch, rsa_keys):
    private_pem, public_pem = rsa_keys
    c = Verifone(
        agreement_code="AGREEMENT123",
        RSA_private_key=private_pem,
        RSA_verifone_public_key=public_pem,
        software_name="ShopSoft",
        version="1.0",
        currency="EUR",
        test_mode=1,
        return_error_dict=1,
    )

    class Resp:
        status_code = 200
        content = b"s-f-1-30_error-message=Bad+request"

    monkeypatch.setattr(c, "get_endpoint_url", lambda: "https://example.test")
    monkeypatch.setattr(vfmod.requests, "post", lambda *args, **kwargs: Resp())

    result = c.send_request({"foo": "bar"})
    assert result == {"s-f-1-30_error-message": "Bad request"}
