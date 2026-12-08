import binascii
import hashlib

import pytest
import requests
from Crypto.PublicKey import RSA

from verifone.verifone import Verifone


@pytest.fixture(scope="module")
def keys():
    key = RSA.generate(1024)
    private = key.exportKey().decode()
    public = key.publickey().exportKey().decode()
    return private, public


@pytest.fixture
def client(keys):
    private, public = keys
    return Verifone(
        "agreement-1", private, public, "shop", "1.0",
        currency="EUR", test_mode=1,
    )


class FakeResponse(object):
    def __init__(self, status_code=200, content=b"a=b"):
        self.status_code = status_code
        self.content = content


def _signed_content(client, values):
    sig1 = client.generate_signature(values, "SHA1").decode()
    sig2 = client.generate_signature(values, "SHA512").decode()
    parts = ["%s=%s" % (k, v) for k, v in values.items()]
    parts.append("s-t-256-256_signature-one=" + sig1)
    parts.append("s-t-256-256_signature-two=" + sig2)
    return "&".join(parts).encode()


def test_endpoints_test_and_production_mode(client):
    assert client.endpoint == "https://epayment.test.point.fi/pw/serverinterface"
    assert client.endpoint2 == "https://epayment.test.point.fi/pw/serverinterface"
    assert client.posturl1 == "https://epayment.test.point.fi/pw/payment"
    assert client.posturl2 == "https://epayment.test.point.fi/pw/payment"
    client.test_mode = 0
    assert client.endpoint == "https://epayment1.point.fi/pw/serverinterface"
    assert client.endpoint2 == "https://epayment2.point.fi/pw/serverinterface"
    assert client.posturl1 == "https://epayment1.point.fi/pw/payment"
    assert client.posturl2 == "https://epayment2.point.fi/pw/payment"


def test_posturl_test_mode_no_network(client, monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("network must not be used")
    monkeypatch.setattr(requests, "post", boom)
    assert client.posturl == "https://epayment.test.point.fi/pw/payment"


def test_posturl_production_falls_back_to_second_node(client, monkeypatch):
    client.test_mode = 0
    calls = []

    def fake_post(url, *args, **kwargs):
        calls.append(url)
        return FakeResponse(500 if "epayment1" in url else 200)

    monkeypatch.setattr(requests, "post", fake_post)
    assert client.posturl == "https://epayment2.point.fi/pw/payment"
    assert len(calls) == 2


def test_get_endpoint_url_production_primary_ok(client, monkeypatch):
    client.test_mode = 0
    monkeypatch.setattr(requests, "post", lambda *a, **k: FakeResponse(200))
    assert client.get_endpoint_url() == "https://epayment1.point.fi/pw/serverinterface"


def test_test_mode_setter(client):
    client.test_mode = 0
    assert client.test_mode == 0
    client.test_mode = 1
    assert client.test_mode == 1
    client.test_mode = None
    assert client.test_mode == 0
    with pytest.raises(ValueError):
        client.test_mode = 2


def test_currency_numeric_and_setter(client):
    assert client.currency == "978"
    client.currency = "usd"
    assert client.currency == "840"


@pytest.mark.parametrize("bad", ["", "EU", "EURO", "E1R", "12 "])
def test_currency_setter_rejects_invalid_format(client, bad):
    with pytest.raises(ValueError):
        client.currency = bad


def test_check_currency_defaults_and_normalizes(client):
    assert client.check_currency("usd") == "USD"
    assert client.check_currency("") == "EUR"
    assert client.check_currency("EU") == "EUR"
    assert client.check_currency("12$") == "EUR"


def test_get_plaintext_sorted_with_trailing_semicolon(client):
    data = {"b": 2, "a": "x", "c": "z"}
    assert client.get_plaintext(data) == b"a=x;b=2;c=z;"


def test_get_substring_and_format_to_integer(client):
    assert client.get_substring("abcdef", 3) == "abc"
    assert client.get_substring("ab", 3) == "ab"
    assert client.get_substring(123456, 3) == "123"
    assert client.format_to_integer(1.23) == 123
    assert client.format_to_integer(19.99) == 1999
    assert client.format_to_integer(5) == 500


def test_generate_token_matches_sha256(client):
    token = client.generate_token("order1", "2020-01-01 10:00:00")
    expected = hashlib.sha256(
        b"agreement-1;order1;2020-01-01 10:00:00").hexdigest()[:32].upper()
    assert token == expected
    assert len(token) == 32


def test_build_product_data(client):
    products = [
        {"name": "N" * 40, "pieces": 2, "vat": 24, "amount_gross": 12.4,
         "amount_net": 10, "unit_cost_gross": 6.2, "unit_cost": 5, "discount": 10},
        {"name": "Simple", "pieces": 1, "vat": 0},
    ]
    result = client.build_product_data(products)
    assert result["s-t-1-30_bi-name-0"] == "N" * 30
    assert result["i-t-1-11_bi-unit-count-0"] == 2
    assert result["i-t-1-4_bi-vat-percentage-0"] == 2400
    assert result["i-t-1-4_bi-discount-percentage-0"] == 1000
    assert result["l-t-1-20_bi-gross-amount-0"] == 1240
    assert result["l-t-1-20_bi-net-amount-0"] == 1000
    assert result["l-t-1-20_bi-unit-gross-cost-0"] == 620
    assert result["l-t-1-20_bi-unit-cost-0"] == 500
    assert result["i-t-1-4_bi-discount-percentage-1"] == 0
    assert "l-t-1-20_bi-net-amount-1" not in result


def test_check_product_names_truncates_only_name_keys(client):
    data = {"s-t-1-30_bi-name-0": "x" * 50, "other": "y" * 50}
    client.check_product_names(data)
    assert data["s-t-1-30_bi-name-0"] == "x" * 30
    assert data["other"] == "y" * 50


def test_signature_roundtrip_and_tamper(client):
    plaintext = client.get_plaintext({"a": "1", "b": "2"})
    for sig_type in ("SHA1", "SHA512"):
        sig = client.generate_signature({"a": "1", "b": "2"}, sig_type)
        assert sig == sig.upper()
        assert client.verify_signature(sig, sig_type, plaintext) is True
        assert client.verify_signature(sig, sig_type, b"a=1;b=3;") is False


def test_generate_signature_invalid_type_raises(client):
    with pytest.raises(ValueError):
        client.generate_signature({"a": "1"}, "MD5")


def test_verify_signature_unknown_type_returns_false(client):
    sig = client.generate_signature({"a": "1"}, "SHA1")
    assert client.verify_signature(sig, "MD5", b"a=1;") is False


def test_parse_response_unquotes_values(client):
    content = b"key1=2018-08-03+06%3A59%3A52&key2=value"
    assert client.parse_response(content) == {
        "key1": "2018-08-03 06:59:52",
        "key2": "value",
    }


def test_verify_response_valid_and_tampered(client):
    values = {"i-f-1-1_availability": "2", "other": "abc"}
    parsed = {
        "i-f-1-1_availability": "2",
        "other": "abc",
        "s-t-1-40_submit": "ignored",
        "s-t-256-256_signature-one": client.generate_signature(values, "SHA1").decode(),
        "s-t-256-256_signature-two": client.generate_signature(values, "SHA512").decode(),
    }
    assert client.verify_response(parsed) is True

    parsed["other"] = "tampered"
    with pytest.raises(ValueError):
        client.verify_response(parsed)


def test_send_request_success(client, monkeypatch):
    calls = []
    response_values = {"i-f-1-1_availability": "2"}
    content = _signed_content(client, response_values)

    def fake_post(url, headers=None, data=None):
        calls.append((url, headers, data))
        if data is None:
            return FakeResponse(200, b"")
        return FakeResponse(200, content)

    monkeypatch.setattr(requests, "post", fake_post)
    result = client.is_available()

    assert result["i-f-1-1_availability"] == "2"
    sent = calls[-1][2]
    assert sent["s-f-1-30_operation"] == "is-available"
    assert sent["s-f-1-36_merchant-agreement-code"] == "agreement-1"
    assert sent["s-f-1-30_software"] == "shop"
    assert sent["s-f-1-10_software-version"] == "1.0"
    assert sent["i-f-1-11_interface-version"] == "5"
    assert "s-t-256-256_signature-one" in sent
    assert "s-t-256-256_signature-two" in sent
    assert calls[-1][1]["Content-Type"] == "application/x-www-form-urlencoded"


def test_send_request_error_handling(keys, monkeypatch):
    private, public = keys
    monkeypatch.setattr(
        requests, "post",
        lambda *a, **k: FakeResponse(200, b"s-f-1-30_error-message=Bad+thing"))

    raising = Verifone("a", private, public, "shop", "1", test_mode=1)
    with pytest.raises(ValueError) as exc:
        raising.send_request({"x": "y"})
    assert "Bad thing" in str(exc.value)

    returning = Verifone("a", private, public, "shop", "1", test_mode=1,
                         return_error_dict=1)
    assert returning.send_request({"x": "y"}) == {"s-f-1-30_error-message": "Bad thing"}


def test_send_request_http_error_and_empty_content(client, monkeypatch):
    monkeypatch.setattr(requests, "post", lambda *a, **k: FakeResponse(500, b"oops"))
    with pytest.raises(ConnectionError):
        client.send_request({"x": "y"})

    monkeypatch.setattr(requests, "post", lambda *a, **k: FakeResponse(200, b""))
    with pytest.raises(ValueError):
        client.send_request({"x": "y"})


def test_simple_operations_build_options(client, monkeypatch):
    captured = []
    monkeypatch.setattr(client, "send_request",
                        lambda options: captured.append(options) or {"ok": 1})

    client.list_payment_methods()
    client.remove_saved_payment_method(42)
    client.list_transaction_numbers("ORD-1")
    client.get_payment_link_status("LINK1")
    client.reactivate_payment_link("LINK1", "2030-01-01 00:00:00")
    client.refund_payment({"l-f-1-20_refund-amount": 100})

    assert captured[0] == {"s-f-1-30_operation": "list-payment-methods",
                           "i-f-1-3_currency-code": "978"}
    assert captured[1]["s-f-1-30_operation"] == "remove-saved-payment-method"
    assert captured[1]["l-t-1-20_saved-payment-method-id"] == 42
    assert captured[2]["s-f-1-36_order-number"] == "ORD-1"
    assert captured[3]["s-t-1-36_payment-link-number"] == "LINK1"
    assert captured[4]["t-f-14-19_order-expiry-timestamp"] == "2030-01-01 00:00:00"
    assert captured[5]["s-f-1-30_operation"] == "refund-payment"
    assert captured[5]["i-f-1-3_refund-currency-code"] == "978"
    assert captured[5]["l-f-1-20_refund-amount"] == 100


def test_process_payment_adds_timestamps_and_country(client, monkeypatch):
    captured = []
    monkeypatch.setattr(client, "send_request",
                        lambda options: captured.append(options) or {})
    data = {
        "s-f-1-36_order-number": "1",
        "i-t-1-3_delivery-address-country-code": "FI",
        "s-t-1-30_bi-name-0": "n" * 45,
    }
    client.process_payment(data)
    options = captured[0]
    assert options["s-f-1-30_operation"] == "process-payment"
    assert options["i-f-1-3_order-currency-code"] == "978"
    assert options["i-t-1-3_delivery-address-country-code"] == "246"
    assert len(options["t-f-14-19_payment-timestamp"]) == 19
    assert options["t-f-14-19_order-timestamp"] == options["t-f-14-19_payment-timestamp"]
    assert options["s-t-1-30_bi-name-0"] == "n" * 30


def test_process_payment_keeps_given_timestamps(client, monkeypatch):
    captured = []
    monkeypatch.setattr(client, "send_request",
                        lambda options: captured.append(options) or {})
    client.process_payment({
        "t-f-14-19_payment-timestamp": "2020-01-01 00:00:00",
        "t-f-14-19_order-timestamp": "2020-01-02 00:00:00",
    })
    assert captured[0]["t-f-14-19_payment-timestamp"] == "2020-01-01 00:00:00"
    assert captured[0]["t-f-14-19_order-timestamp"] == "2020-01-02 00:00:00"


def test_generate_payment_link_converts_lowercase_country(client, monkeypatch):
    captured = []
    monkeypatch.setattr(client, "send_request",
                        lambda options: captured.append(options) or {})
    client.generate_payment_link({"i-t-1-3_delivery-address-country-code": "fi"})
    assert captured[0]["s-f-1-30_operation"] == "generate-payment-link"
    assert captured[0]["i-t-1-3_delivery-address-country-code"] == "246"


def _payment_data():
    return {
        "order_number": "ORDER1",
        "locale": "fi_FI",
        "amount_gross": 12.4,
        "amount_net": 10,
        "vat_amount": 2.4,
        "first_name": "F" * 40,
        "last_name": "Last",
        "email": "a@example.com",
        "phone": "123456",
        "country": "fi",
        "note": "n" * 50,
        "cancel_url": "https://example.com/cancel",
        "error_url": "https://example.com/error",
        "expired_url": "https://example.com/expired",
        "rejected_url": "https://example.com/rejected",
        "success_url": "https://example.com/success",
        "success_url_server": "https://example.com/server",
        "products": [{"name": "Item", "pieces": 1, "vat": 24, "amount_gross": 12.4}],
    }


def test_generate_payment_data_fields_and_signatures(client):
    values = client.generate_payment_data(_payment_data())

    assert values["s-f-1-36_merchant-agreement-code"] == "agreement-1"
    assert values["s-f-1-36_order-number"] == "ORDER1"
    assert values["i-f-1-3_order-currency-code"] == "978"
    assert values["s-f-1-30_buyer-first-name"] == "F" * 30
    assert values["l-f-1-20_order-gross-amount"] == 1240
    assert values["l-f-1-20_order-net-amount"] == 1000
    assert values["l-f-1-20_order-vat-amount"] == 240
    assert values["s-t-1-30_buyer-phone-number"] == "123456"
    assert values["i-t-1-3_delivery-address-country-code"] == "246"
    assert values["s-t-1-36_order-note"] == "n" * 36
    assert values["i-t-1-1_skip-confirmation-page"] == 0
    assert values["s-t-1-30_style-code"] == ""
    assert values["s-t-1-30_bi-name-0"] if "s-t-1-30_bi-name-0" in values else True
    assert values["s-t-1-30_bi-name-0".replace("s-t-1-30_bi-name-0", "s-t-1-30_bi-name-0")] == "Item"
    assert len(values["s-f-32-32_payment-token"]) == 32

    sig1 = values.pop("s-t-256-256_signature-one")
    sig2 = values.pop("s-t-256-256_signature-two")
    plaintext = client.get_plaintext(values)
    assert client.verify_signature(sig1, "SHA1", plaintext) is True
    assert client.verify_signature(sig2, "SHA512", plaintext) is True


def test_generate_payment_data_empty_returns_none(client):
    assert client.generate_payment_data({}) is None
