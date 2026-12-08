import hashlib

import pytest
import requests
from Crypto.PublicKey import RSA

from verifone.verifone import Verifone


class FakeResponse(object):
    def __init__(self, status_code=200, content=b""):
        self.status_code = status_code
        self.content = content


@pytest.fixture(scope="module")
def rsa_key():
    return RSA.generate(1024)


@pytest.fixture
def client(rsa_key):
    private = rsa_key.export_key().decode()
    public = rsa_key.publickey().export_key().decode()
    return Verifone("agreement-1", private, public, "Shop", "1.0", test_mode=1)


def _signed_content(client, resp):
    sig1 = client.generate_signature(resp, "SHA1").decode()
    sig2 = client.generate_signature(resp, "SHA512").decode()
    full = dict(resp)
    full["s-t-256-256_signature-one"] = sig1
    full["s-t-256-256_signature-two"] = sig2
    return "&".join("%s=%s" % (k, v) for k, v in full.items()).encode()


def test_endpoints_test_and_production(client):
    assert client.endpoint == "https://epayment.test.point.fi/pw/serverinterface"
    assert client.endpoint2 == "https://epayment.test.point.fi/pw/serverinterface"
    assert client.posturl1 == "https://epayment.test.point.fi/pw/payment"
    assert client.posturl == "https://epayment.test.point.fi/pw/payment"
    client.test_mode = 0
    assert client.endpoint == "https://epayment1.point.fi/pw/serverinterface"
    assert client.endpoint2 == "https://epayment2.point.fi/pw/serverinterface"
    assert client.posturl1 == "https://epayment1.point.fi/pw/payment"
    assert client.posturl2 == "https://epayment2.point.fi/pw/payment"


def test_posturl_and_endpoint_fallback_in_production(client, monkeypatch):
    client.test_mode = 0
    monkeypatch.setattr(requests, "post", lambda *a, **k: FakeResponse(200))
    assert client.posturl == "https://epayment1.point.fi/pw/payment"
    assert client.get_endpoint_url() == "https://epayment1.point.fi/pw/serverinterface"

    monkeypatch.setattr(requests, "post", lambda *a, **k: FakeResponse(500))
    assert client.posturl == "https://epayment2.point.fi/pw/payment"
    assert client.get_endpoint_url() == "https://epayment2.point.fi/pw/serverinterface"


def test_test_mode_setter(client):
    client.test_mode = 0
    assert client.test_mode == 0
    client.test_mode = 1
    assert client.test_mode == 1
    client.test_mode = None
    assert client.test_mode == 0
    with pytest.raises(ValueError):
        client.test_mode = 2


def test_currency_property_and_setter(client):
    assert client.currency == "978"
    client.currency = "usd"
    assert client._currency == "USD"
    assert client.currency == "840"


@pytest.mark.parametrize("bad", ["", "EU", "EURO", "E1R"])
def test_currency_setter_rejects_invalid(client, bad):
    with pytest.raises(ValueError):
        client.currency = bad


def test_check_currency_defaults_and_uppercases(client):
    assert client.check_currency("usd") == "USD"
    assert client.check_currency("EU") == "EUR"
    assert client.check_currency("12A") == "EUR"
    assert client.check_currency("") == "EUR"


def test_get_plaintext_sorted_and_terminated(client):
    text = client.get_plaintext({"b": 2, "a": "x", "c": "ä"})
    assert text == u"a=x;b=2;c=ä;".encode("utf-8")


def test_generate_and_verify_signature_roundtrip(client):
    plaintext = client.get_plaintext({"a": 1, "b": "two"})
    for sig_type in ("SHA1", "SHA512"):
        sig = client.generate_signature({"a": 1, "b": "two"}, sig_type)
        assert sig == sig.upper()
        assert len(sig) == 256  # 128 byte hex string
        assert client.verify_signature(sig, sig_type, plaintext)
        assert not client.verify_signature(sig, sig_type, plaintext + b"x")


def test_generate_signature_wrong_type(client):
    with pytest.raises(ValueError):
        client.generate_signature({"a": 1}, "MD5")


def test_verify_signature_unknown_type_returns_false(client):
    assert client.verify_signature(b"00", "MD5", b"text") is False


def test_verify_response_valid_and_tampered(client):
    resp = {"i-f-1-1_availability": "2", "s-f-1-30_operation": "is-available"}
    sig1 = client.generate_signature(resp, "SHA1").decode()
    sig2 = client.generate_signature(resp, "SHA512").decode()
    data = dict(resp)
    data["s-t-256-256_signature-one"] = sig1
    data["s-t-256-256_signature-two"] = sig2
    data["s-t-1-40_submit"] = "ignored"
    assert client.verify_response(data) is True

    data["i-f-1-1_availability"] = "0"
    with pytest.raises(ValueError):
        client.verify_response(data)


def test_parse_response_unquotes_values(client):
    result = client.parse_response(b"a=1&t=2018-08-03+06%3A59%3A52&c=x")
    assert result == {"a": "1", "t": "2018-08-03 06:59:52", "c": "x"}


def test_generate_token(client):
    token = client.generate_token("order1", "2020-01-01 00:00:00")
    expected = hashlib.sha256(
        b"agreement-1;order1;2020-01-01 00:00:00"
    ).hexdigest()[:32].upper()
    assert token == expected
    assert len(token) == 32


def test_get_substring_and_format_to_integer(client):
    assert client.get_substring("abcdef", 3) == "abc"
    assert client.get_substring("ab", 3) == "ab"
    assert client.get_substring(12345, 3) == "123"
    assert client.format_to_integer(1.23) == 123
    assert client.format_to_integer(19.99) == 1999
    assert client.format_to_integer(5) == 500


def test_build_product_data_and_check_product_names(client):
    products = [
        {"name": "x" * 40, "pieces": 2, "vat": 24, "amount_gross": 12.4,
         "amount_net": 10, "unit_cost": 5, "unit_cost_gross": 6.2},
        {"name": "Plain", "pieces": 1, "vat": 10, "discount": 5.5},
    ]
    result = client.build_product_data(products)
    assert result["s-t-1-30_bi-name-0"] == "x" * 30
    assert result["i-t-1-11_bi-unit-count-0"] == 2
    assert result["i-t-1-4_bi-vat-percentage-0"] == 2400
    assert result["i-t-1-4_bi-discount-percentage-0"] == 0
    assert result["l-t-1-20_bi-gross-amount-0"] == 1240
    assert result["l-t-1-20_bi-net-amount-0"] == 1000
    assert result["l-t-1-20_bi-unit-cost-0"] == 500
    assert result["l-t-1-20_bi-unit-gross-cost-0"] == 620
    assert result["i-t-1-4_bi-discount-percentage-1"] == 550
    assert "l-t-1-20_bi-net-amount-1" not in result

    data = {"s-t-1-30_bi-name-0": "y" * 50, "other": "z" * 50}
    client.check_product_names(data)
    assert data["s-t-1-30_bi-name-0"] == "y" * 30
    assert data["other"] == "z" * 50


def test_send_request_success(client, monkeypatch):
    resp = {"i-f-1-1_availability": "2", "s-f-1-30_operation": "is-available"}
    content = _signed_content(client, resp)
    calls = []

    def fake_post(url, headers=None, data=None):
        calls.append((url, headers, data))
        if data is None:
            return FakeResponse(200, b"")
        return FakeResponse(200, content)

    monkeypatch.setattr(requests, "post", fake_post)
    result = client.is_available()

    assert result["i-f-1-1_availability"] == "2"
    sent = calls[-1]
    assert sent[0] == client.endpoint
    assert sent[1] == {"Content-Type": "application/x-www-form-urlencoded"}
    assert sent[2]["s-f-1-30_operation"] == "is-available"
    assert sent[2]["s-f-1-36_merchant-agreement-code"] == "agreement-1"
    assert "s-t-256-256_signature-one" in sent[2]
    assert "s-t-256-256_signature-two" in sent[2]


def test_send_request_http_error_and_empty_content(client, monkeypatch):
    monkeypatch.setattr(requests, "post", lambda *a, **k: FakeResponse(500, b"boom"))
    with pytest.raises(ConnectionError):
        client.send_request({"s-f-1-30_operation": "x"})

    monkeypatch.setattr(requests, "post", lambda *a, **k: FakeResponse(200, b""))
    with pytest.raises(ValueError):
        client.send_request({"s-f-1-30_operation": "x"})


def test_send_request_error_message_handling(client, monkeypatch):
    content = b"s-f-1-30_error-message=Bad+thing"
    monkeypatch.setattr(requests, "post", lambda *a, **k: FakeResponse(200, content))
    with pytest.raises(ValueError):
        client.send_request({"s-f-1-30_operation": "x"})

    client._return_error_dict = 1
    result = client.send_request({"s-f-1-30_operation": "x"})
    assert result == {"s-f-1-30_error-message": "Bad thing"}


def test_simple_operations_build_options(client):
    client.send_request = lambda options: options

    assert client.list_payment_methods() == {
        "s-f-1-30_operation": "list-payment-methods",
        "i-f-1-3_currency-code": "978",
    }
    assert client.remove_saved_payment_method(7) == {
        "s-f-1-30_operation": "remove-saved-payment-method",
        "l-t-1-20_saved-payment-method-id": 7,
    }
    refund = client.refund_payment({"l-f-1-20_refund-amount": 100})
    assert refund["s-f-1-30_operation"] == "refund-payment"
    assert refund["i-f-1-3_refund-currency-code"] == "978"
    assert refund["l-f-1-20_refund-amount"] == 100
    link = client.reactivate_payment_link("L1", "2030-01-01 00:00:00")
    assert link["s-t-1-36_payment-link-number"] == "L1"
    assert link["t-f-14-19_order-expiry-timestamp"] == "2030-01-01 00:00:00"
    assert client.list_transaction_numbers("O1")["s-f-1-36_order-number"] == "O1"


def test_process_payment_adds_timestamps_country_and_truncates(client):
    client.send_request = lambda options: options
    data = {
        "i-t-1-3_delivery-address-country-code": "FI",
        "s-t-1-30_bi-name-0": "n" * 45,
        "t-f-14-19_order-timestamp": "2020-01-01 00:00:00",
    }
    options = client.process_payment(data)
    assert options["s-f-1-30_operation"] == "process-payment"
    assert options["i-f-1-3_order-currency-code"] == "978"
    assert options["i-t-1-3_delivery-address-country-code"] == "246"
    assert options["s-t-1-30_bi-name-0"] == "n" * 30
    assert options["t-f-14-19_order-timestamp"] == "2020-01-01 00:00:00"
    assert len(options["t-f-14-19_payment-timestamp"]) == 19


def test_generate_payment_link_converts_country(client):
    client.send_request = lambda options: options
    options = client.generate_payment_link(
        {"i-t-1-3_delivery-address-country-code": "fi"}
    )
    assert options["s-f-1-30_operation"] == "generate-payment-link"
    assert options["i-t-1-3_delivery-address-country-code"] == "246"


def _payment_input():
    return {
        "order_number": "ORD1",
        "locale": "fi_FI",
        "first_name": "F" * 40,
        "last_name": "Last",
        "email": "a@example.com",
        "amount_gross": 12.5,
        "amount_net": 10,
        "vat_amount": 2.5,
        "phone": "123",
        "country": "fi",
        "save_method": 1,
        "note": "n" * 50,
        "cancel_url": "http://x/cancel",
        "error_url": "http://x/error",
        "expired_url": "http://x/expired",
        "rejected_url": "http://x/rejected",
        "success_url": "http://x/success",
        "success_url_server": "http://x/server",
        "products": [{"name": "Item", "pieces": 1, "vat": 24, "amount_gross": 12.5}],
    }


def test_generate_payment_data(client):
    values = client.generate_payment_data(_payment_input())

    assert values["s-f-1-36_merchant-agreement-code"] == "agreement-1"
    assert values["s-f-1-30_buyer-first-name"] == "F" * 30
    assert values["l-f-1-20_order-gross-amount"] == 1250
    assert values["l-f-1-20_order-net-amount"] == 1000
    assert values["l-f-1-20_order-vat-amount"] == 250
    assert values["i-t-1-3_delivery-address-country-code"] == "246"
    assert values["i-t-1-1_save-payment-method"] == "1"
    assert values["s-t-1-36_order-note"] == "n" * 36
    assert values["s-t-1-30_style-code"] == ""
    assert values["i-t-1-1_skip-confirmation-page"] == 0
    assert values["s-f-1-30_software"] == "Shop"
    assert values["s-t-1-30_bi-name-0"] == "Item"
    assert len(values["s-f-32-32_payment-token"]) == 32

    # signatures must verify against the values without signatures
    sig1 = values.pop("s-t-256-256_signature-one")
    sig2 = values.pop("s-t-256-256_signature-two")
    plaintext = client.get_plaintext(values)
    assert client.verify_signature(sig1, "SHA1", plaintext)
    assert client.verify_signature(sig2, "SHA512", plaintext)


def test_generate_payment_data_empty_returns_none(client):
    assert client.generate_payment_data({}) is None
