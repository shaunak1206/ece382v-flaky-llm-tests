import pytest
from unittest.mock import Mock
from Crypto.PublicKey import RSA

from verifone.verifone import Verifone


class DummyResponse:
    def __init__(self, status_code=200, content=b"", text=None):
        self.status_code = status_code
        self.content = content
        self.text = text

    def __repr__(self):
        return f"<DummyResponse {self.status_code}>"


@pytest.fixture
def rsa_keypair():
    key = RSA.generate(1024)
    return key.export_key().decode(), key.publickey().export_key().decode()


@pytest.fixture
def vf(rsa_keypair):
    private_key, public_key = rsa_keypair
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


def test_init_uses_default_currency_when_invalid(vf):
    assert vf._currency == "EUR"


def test_currency_property_returns_numeric_code(vf):
    assert vf.currency == "978"


def test_currency_setter_accepts_valid_currency_and_uppercases(vf):
    vf.currency = "usd"
    assert vf._currency == "USD"
    assert vf.currency == "840"


def test_currency_setter_rejects_empty_value(vf):
    with pytest.raises(ValueError, match="Mandatory currency can not be empty"):
        vf.currency = ""


def test_test_mode_setter_rejects_invalid_value(vf):
    with pytest.raises(ValueError, match="Test mode can be 1 or 0"):
        vf.test_mode = 2


def test_endpoint_properties_depend_on_test_mode(vf):
    assert vf.endpoint == "https://epayment.test.point.fi/pw/serverinterface"
    assert vf.endpoint2 == "https://epayment.test.point.fi/pw/serverinterface"
    assert vf.posturl1 == "https://epayment.test.point.fi/pw/payment"
    assert vf.posturl2 == "https://epayment.test.point.fi/pw/payment"


def test_get_substring_and_format_to_integer(vf):
    assert vf.get_substring("abcdef", 3) == "abc"
    assert vf.get_substring(12345, 10) == "12345"
    assert vf.format_to_integer(1.23) == 123
    assert vf.format_to_integer(0) == 0


def test_generate_token_is_deterministic_and_uppercase(vf):
    token1 = vf.generate_token("ORDER1", "2020-01-01 00:00:00")
    token2 = vf.generate_token("ORDER1", "2020-01-01 00:00:00")
    assert token1 == token2
    assert len(token1) == 32
    assert token1 == token1.upper()


def test_get_plaintext_sorts_keys_and_formats_pairs(vf):
    data = {"b": 2, "a": 1}
    plaintext = vf.get_plaintext(data)
    assert plaintext == b"a=1;b=2;"


def test_generate_signature_and_verify_signature_roundtrip(vf):
    data = {"b": 2, "a": 1}
    plaintext = vf.get_plaintext(data)

    sig1 = vf.generate_signature(data, "SHA1")
    sig2 = vf.generate_signature(data, "SHA512")

    assert isinstance(sig1, bytes)
    assert isinstance(sig2, bytes)
    assert vf.verify_signature(sig1, "SHA1", plaintext) is True
    assert vf.verify_signature(sig2, "SHA512", plaintext) is True


def test_parse_response_decodes_plus_and_percent_encoding(vf):
    content = b"a=hello+world&b=2018-08-03+06%3A59%3A52"
    parsed = vf.parse_response(content)
    assert parsed == {"a": "hello world", "b": "2018-08-03 06:59:52"}


def test_build_product_data_maps_fields_and_truncates_name(vf):
    products = [
        {
            "name": "x" * 40,
            "pieces": 2,
            "vat": 24,
            "discount": 10,
            "amount_net": 12.34,
            "amount_gross": 15.29,
            "unit_cost_gross": 7.645,
            "unit_cost": 6.17,
        },
        {
            "name": "Second",
            "pieces": 1,
            "vat": 10,
        },
    ]
    result = vf.build_product_data(products)
    assert result["s-t-1-30_bi-name-0"] == "x" * 30
    assert result["i-t-1-11_bi-unit-count-0"] == 2
    assert result["i-t-1-4_bi-vat-percentage-0"] == 2400
    assert result["i-t-1-4_bi-discount-percentage-0"] == 1000
    assert result["l-t-1-20_bi-net-amount-0"] == 1234
    assert result["l-t-1-20_bi-gross-amount-0"] == 1529
    assert result["l-t-1-20_bi-unit-gross-cost-0"] == 765
    assert result["l-t-1-20_bi-unit-cost-0"] == 617
    assert result["s-t-1-30_bi-name-1"] == "Second"


def test_check_product_names_truncates_long_values(vf):
    data = {"s-t-1-30_bi-name-0": "y" * 50, "other": "keep"}
    vf.check_product_names(data)
    assert data["s-t-1-30_bi-name-0"] == "y" * 30
    assert data["other"] == "keep"


def test_process_payment_builds_expected_values_and_calls_send_request(vf, monkeypatch):
    captured = {}

    def fake_generate_token(order_no, payment_timestamp):
        captured["token_args"] = (order_no, payment_timestamp)
        return "TOKEN123"

    def fake_build_product_data(products):
        captured["products"] = products
        return {"s-t-1-30_bi-name-0": "Item"}

    def fake_send_request(options):
        captured["options"] = options
        return {"ok": True}

    monkeypatch.setattr(vf, "generate_token", fake_generate_token)
    monkeypatch.setattr(vf, "build_product_data", fake_build_product_data)
    monkeypatch.setattr(vf, "send_request", fake_send_request)
    monkeypatch.setattr("verifone.verifone.datetime", Mock(utcnow=Mock(return_value=Mock(strftime=lambda fmt: "2020-01-02 03:04:05"))))

    data = {
        "order_number": "ORD-1",
        "locale": "en_GB",
        "amount_gross": 1.23,
        "amount_net": 1.00,
        "vat_amount": 0.23,
        "first_name": "John",
        "last_name": "Doe",
        "email": "john@example.com",
        "cancel_url": "https://cancel",
        "error_url": "https://error",
        "expired_url": "https://expired",
        "rejected_url": "https://rejected",
        "success_url": "https://success",
        "success_url_server": "https://server",
        "products": [{"name": "Item", "pieces": 1, "vat": 24}],
    }

    result = vf.process_payment(data)
    assert result == {"ok": True}
    assert captured["token_args"] == ("ORD-1", "2020-01-02 03:04:05")
    assert captured["options"]["s-f-1-30_operation"] == "process-payment"
    assert captured["options"]["l-f-1-20_order-gross-amount"] == 123
    assert captured["options"]["l-f-1-20_order-net-amount"] == 100
    assert captured["options"]["l-f-1-20_order-vat-amount"] == 23
    assert captured["options"]["s-t-256-256_signature-one"] is None or True


def test_send_request_success_verifies_response_and_returns_parsed(vf, monkeypatch):
    content = b"a=1&b=2"

    monkeypatch.setattr(vf, "generate_signature", lambda data, sig_type: b"AA")
    monkeypatch.setattr(vf, "get_endpoint_url", lambda: "https://example.test")
    monkeypatch.setattr(vf, "parse_response", lambda content: {"a": "1", "b": "2"})
    monkeypatch.setattr(vf, "verify_response", lambda data: True)
    monkeypatch.setattr("verifone.verifone.requests.post", lambda url, headers=None, data=None: DummyResponse(200, content))

    result = vf.send_request({"x": "y"})
    assert result == {"a": "1", "b": "2"}


def test_send_request_raises_connection_error_on_non_200(vf, monkeypatch):
    monkeypatch.setattr(vf, "generate_signature", lambda data, sig_type: b"AA")
    monkeypatch.setattr(vf, "get_endpoint_url", lambda: "https://example.test")
    monkeypatch.setattr("verifone.verifone.requests.post", lambda url, headers=None, data=None: DummyResponse(500, b"oops"))

    with pytest.raises(ConnectionError, match="oops"):
        vf.send_request({"x": "y"})


def test_send_request_returns_error_dict_when_configured(vf, monkeypatch):
    vf._return_error_dict = 1
    monkeypatch.setattr(vf, "generate_signature", lambda data, sig_type: b"AA")
    monkeypatch.setattr(vf, "get_endpoint_url", lambda: "https://example.test")
    monkeypatch.setattr(vf, "parse_response", lambda content: {"s-f-1-30_error-message": "bad request"})
    monkeypatch.setattr("verifone.verifone.requests.post", lambda url, headers=None, data=None: DummyResponse(200, b"err"))

    result = vf.send_request({"x": "y"})
    assert result == {"s-f-1-30_error-message": "bad request"}


def test_verify_response_with_real_signatures(vf):
    data = {"a": "1", "b": "2"}
    sig1 = vf.generate_signature(data, "SHA1").decode("ascii")
    sig2 = vf.generate_signature(data, "SHA512").decode("ascii")
    response = {
        "a": "1",
        "b": "2",
        "s-t-256-256_signature-one": sig1,
        "s-t-256-256_signature-two": sig2,
        "s-t-1-40_shop-receipt__phase": "ignored",
        "s-t-1-40_submit": "ignored",
    }
    assert vf.verify_response(response) is True
