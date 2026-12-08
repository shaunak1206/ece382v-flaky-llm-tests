import pytest
from Crypto.PublicKey import RSA

import verifone.verifone as vfmod
from verifone.verifone import Verifone


@pytest.fixture
def rsa_keys():
    private_key = RSA.generate(1024)
    return private_key.export_key().decode(), private_key.publickey().export_key().decode()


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


def test_endpoint_and_posturl_use_test_mode(client, monkeypatch):
    calls = []

    class Resp:
        def __init__(self, status_code=200):
            self.status_code = status_code
            self.content = b"ok"

    def fake_post(url, headers=None, data=None):
        calls.append(url)
        return Resp(200)

    monkeypatch.setattr(vfmod.requests, "post", fake_post)
    assert client.endpoint == "https://epayment.test.point.fi/pw/serverinterface"
    assert client.endpoint2 == "https://epayment.test.point.fi/pw/serverinterface"
    assert client.posturl1 == "https://epayment.test.point.fi/pw/payment"
    assert client.posturl2 == "https://epayment.test.point.fi/pw/payment"
    assert client.posturl == "https://epayment.test.point.fi/pw/payment"
    assert calls == []


def test_posturl_fallbacks_to_second_production_node(client, monkeypatch):
    client.test_mode = 0

    class Resp:
        def __init__(self, status_code):
            self.status_code = status_code
            self.content = b""

    calls = []

    def fake_post(url, headers=None, data=None):
        calls.append(url)
        return Resp(500 if len(calls) == 1 else 200)

    monkeypatch.setattr(vfmod.requests, "post", fake_post)
    assert client.posturl == "https://epayment2.point.fi/pw/payment"
    assert calls == [
        "https://epayment1.point.fi/pw/payment",
        "https://epayment2.point.fi/pw/payment",
    ]


def test_check_currency_uses_default_for_invalid_inputs(client):
    assert client.check_currency("") == "EUR"
    assert client.check_currency("12") == "EUR"
    assert client.check_currency("FOO") == "EUR"


def test_currency_property_returns_numeric_iso_code(client):
    assert client.currency == "978"


def test_currency_setter_validates_and_normalizes(client):
    client.currency = "usd"
    assert client._currency == "USD"
    assert client.currency == "840"


def test_currency_setter_rejects_invalid_values(client):
    with pytest.raises(ValueError):
        client.currency = ""
    with pytest.raises(ValueError):
        client.currency = "EU"
    with pytest.raises(ValueError):
        client.currency = "EU1"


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


def test_generate_token_is_deterministic(client):
    token1 = client.generate_token("ORDER-1", "2020-01-01 00:00:00")
    token2 = client.generate_token("ORDER-1", "2020-01-01 00:00:00")
    assert token1 == token2
    assert len(token1) == 32
    assert token1.isupper()


def test_parse_response_decodes_plus_and_percent_escapes(client):
    parsed = client.parse_response(
        b"a=hello+world&b=2018-08-03+06%3A59%3A52&c=1%2B2"
    )
    assert parsed == {
        "a": "hello world",
        "b": "2018-08-03 06:59:52",
        "c": "1+2",
    }


def test_build_product_data_formats_optional_fields(client):
    products = [
        {
            "name": "Very long product name that should be trimmed",
            "pieces": 2,
            "vat": 24,
            "discount": 10,
            "amount_net": 1.11,
            "amount_gross": 1.22,
            "unit_cost_gross": 0.61,
            "unit_cost": 0.55,
        },
        {
            "name": "Second",
            "pieces": 1,
            "vat": 0,
        },
    ]
    result = client.build_product_data(products)
    assert result["s-t-1-30_bi-name-0"] == "Very long product name that sh"
    assert result["i-t-1-11_bi-unit-count-0"] == 2
    assert result["i-t-1-4_bi-vat-percentage-0"] == 2400
    assert result["i-t-1-4_bi-discount-percentage-0"] == 1000
    assert result["l-t-1-20_bi-net-amount-0"] == 111
    assert result["l-t-1-20_bi-gross-amount-0"] == 122
    assert result["l-t-1-20_bi-unit-gross-cost-0"] == 61
    assert result["l-t-1-20_bi-unit-cost-0"] == 55
    assert result["s-t-1-30_bi-name-1"] == "Second"


def test_generate_signature_and_verify_signature_roundtrip(client):
    data = {"a": "1", "b": "2"}
    plaintext = client.get_plaintext(data)
    sig1 = client.generate_signature(data, "SHA1")
    sig2 = client.generate_signature(data, "SHA512")
    assert client.verify_signature(sig1, "SHA1", plaintext)
    assert client.verify_signature(sig2, "SHA512", plaintext)


def test_verify_response_removes_ephemeral_keys_and_validates(client, monkeypatch):
    captured = {}

    def fake_get_plaintext(data):
        captured["data"] = data.copy()
        return b"plaintext"

    monkeypatch.setattr(client, "get_plaintext", fake_get_plaintext)
    monkeypatch.setattr(client, "verify_signature", lambda sig, typ, pt: True)

    response = {
        "foo": "bar",
        "s-t-256-256_signature-one": "AAA",
        "s-t-256-256_signature-two": "BBB",
        "s-t-1-40_shop-receipt__phase": "x",
        "s-t-1-40_shop-order__phase": "y",
        "s-t-1-40_submit": "z",
    }
    assert client.verify_response(response) is True
    assert captured["data"] == {"foo": "bar"}


def test_send_request_success_flow(client, monkeypatch):
    monkeypatch.setattr(client, "get_endpoint_url", lambda: "https://example.test")
    monkeypatch.setattr(client, "generate_signature", lambda data, typ: f"{typ}-SIG")
    monkeypatch.setattr(client, "verify_response", lambda data: True)

    class Resp:
        status_code = 200
        content = b"foo=bar&s-t-256-256_signature-one=AAA&s-t-256-256_signature-two=BBB"

    captured = {}

    def fake_post(url, headers=None, data=None):
        captured["url"] = url
        captured["headers"] = headers
        captured["data"] = data.copy()
        return Resp()

    monkeypatch.setattr(vfmod.requests, "post", fake_post)

    result = client.send_request({"x": "y"})
    assert result["foo"] == "bar"
    assert captured["url"] == "https://example.test"
    assert captured["headers"]["Content-Type"] == "application/x-www-form-urlencoded"
    assert captured["data"]["x"] == "y"
    assert captured["data"]["s-t-256-256_signature-one"] == "SHA1-SIG"
    assert captured["data"]["s-t-256-256_signature-two"] == "SHA512-SIG"


def test_send_request_raises_for_http_error(client, monkeypatch):
    monkeypatch.setattr(client, "get_endpoint_url", lambda: "https://example.test")
    monkeypatch.setattr(client, "generate_signature", lambda data, typ: "SIG")

    class Resp:
        status_code = 500
        content = b"boom"

    monkeypatch.setattr(vfmod.requests, "post", lambda *a, **k: Resp())
    with pytest.raises(ConnectionError):
        client.send_request({"x": "y"})


def test_send_request_raises_for_empty_content(client, monkeypatch):
    monkeypatch.setattr(client, "get_endpoint_url", lambda: "https://example.test")
    monkeypatch.setattr(client, "generate_signature", lambda data, typ: "SIG")

    class Resp:
        status_code = 200
        content = b""

    monkeypatch.setattr(vfmod.requests, "post", lambda *a, **k: Resp())
    with pytest.raises(ValueError, match="No content returned"):
        client.send_request({"x": "y"})
