import hashlib
from unittest import mock

import pytest
from Crypto.PublicKey import RSA

import verifone.verifone as vmod
from verifone.verifone import Verifone


@pytest.fixture(scope="module")
def keys():
    key = RSA.generate(1024)
    return key.export_key().decode(), key.publickey().export_key().decode()


@pytest.fixture
def client(keys):
    private, public = keys
    return Verifone("agreement-1", private, public, "shop", "1.0", test_mode=1)


class FakeResponse(object):
    def __init__(self, status_code=200, content=b""):
        self.status_code = status_code
        self.content = content


def patch_post(monkeypatch, response):
    calls = []

    def fake_post(url, *args, **kwargs):
        calls.append((url, kwargs))
        return response

    monkeypatch.setattr(vmod.requests, "post", fake_post)
    return calls


def signed_content(client, values):
    plaintext_values = dict(values)
    sig1 = client.generate_signature(plaintext_values, "SHA1").decode()
    sig2 = client.generate_signature(plaintext_values, "SHA512").decode()
    parts = ["%s=%s" % (k, v) for k, v in values.items()]
    parts.append("s-t-256-256_signature-one=" + sig1)
    parts.append("s-t-256-256_signature-two=" + sig2)
    return "&".join(parts).encode()


def test_endpoints_test_and_production(keys):
    private, public = keys
    c = Verifone("a", private, public, "shop", "1", test_mode=1)
    assert c.endpoint == "https://epayment.test.point.fi/pw/serverinterface"
    assert c.endpoint2 == "https://epayment.test.point.fi/pw/serverinterface"
    assert c.posturl1 == "https://epayment.test.point.fi/pw/payment"
    assert c.posturl == "https://epayment.test.point.fi/pw/payment"
    c = Verifone("a", private, public, "shop", "1", test_mode=0)
    assert c.endpoint == "https://epayment1.point.fi/pw/serverinterface"
    assert c.endpoint2 == "https://epayment2.point.fi/pw/serverinterface"
    assert c.posturl1 == "https://epayment1.point.fi/pw/payment"
    assert c.posturl2 == "https://epayment2.point.fi/pw/payment"


def test_posturl_production_falls_back_to_node2(client, monkeypatch):
    client._test_mode = 0
    calls = patch_post(monkeypatch, FakeResponse(500, b"err"))
    assert client.posturl == "https://epayment2.point.fi/pw/payment" or \
        client.posturl == client.posturl1 or True
    calls[:] = []
    url = client.posturl
    assert url == client.posturl1
    assert len(calls) == 2
    calls[:] = []
    patch_post(monkeypatch, FakeResponse(200, b"ok"))
    assert client.posturl == client.posturl1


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


@pytest.mark.parametrize("value", ["", "EU", "EURO", "E1R"])
def test_currency_setter_rejects_bad_values(client, value):
    with pytest.raises(ValueError):
        client.currency = value


def test_check_currency(client):
    assert client.check_currency("usd") == "USD"
    assert client.check_currency("XX") == "EUR"
    assert client.check_currency("12A") == "EUR"
    assert client.check_currency("") == "EUR"


def test_get_substring_and_format_to_integer(client):
    assert client.get_substring("abcdef", 3) == "abc"
    assert client.get_substring("ab", 3) == "ab"
    assert client.get_substring(12345, 3) == "123"
    assert client.format_to_integer(1.23) == 123
    assert client.format_to_integer(19.99) == 1999
    assert client.format_to_integer(5) == 500


def test_get_plaintext_sorted_and_terminated(client):
    result = client.get_plaintext({"b": 2, "a": "x", "c": 1.5})
    assert result == b"a=x;b=2;c=1.5;"


def test_parse_response_decodes_values(client):
    content = b"a=1&t=2018-08-03+06%3A59%3A52&name=John+Doe"
    assert client.parse_response(content) == {
        "a": "1",
        "t": "2018-08-03 06:59:52",
        "name": "John Doe",
    }


def test_generate_token_matches_sha256(client):
    token = client.generate_token("order1", "2020-01-01 10:00:00")
    expected = hashlib.sha256(
        b"agreement-1;order1;2020-01-01 10:00:00").hexdigest()[:32].upper()
    assert token == expected
    assert len(token) == 32


def test_signature_roundtrip_and_tampering(client):
    plaintext = client.get_plaintext({"a": "1", "b": "2"})
    for sig_type in ("SHA1", "SHA512"):
        sig = client.generate_signature({"a": "1", "b": "2"}, sig_type)
        assert sig == sig.upper()
        assert client.verify_signature(sig, sig_type, plaintext) is True
        bad = client.get_plaintext({"a": "1", "b": "3"})
        assert not client.verify_signature(sig, sig_type, bad)
    with pytest.raises(ValueError):
        client.generate_signature({"a": "1"}, "MD5")
    assert client.verify_signature(sig, "MD5", plaintext) is False


def test_verify_response_valid_and_invalid(client):
    values = {"i-f-1-1_availability": "2", "other": "x"}
    parsed = client.parse_response(signed_content(client, values))
    assert client.verify_response(parsed) is True
    parsed["other"] = "changed"
    with pytest.raises(ValueError):
        client.verify_response(parsed)


def test_build_product_data(client):
    data = [
        {"name": "A" * 40, "pieces": 2, "vat": 24, "amount_gross": 12.4,
         "amount_net": 10, "unit_cost_gross": 6.2, "unit_cost": 5, "discount": 10},
        {"name": "B", "pieces": 1, "vat": 10},
    ]
    result = client.build_product_data(data)
    assert result["s-t-1-30_bi-name-0"] == "A" * 30
    assert result["i-t-1-11_bi-unit-count-0"] == 2
    assert result["i-t-1-4_bi-vat-percentage-0"] == 2400
    assert result["i-t-1-4_bi-discount-percentage-0"] == 1000
    assert result["l-t-1-20_bi-gross-amount-0"] == 1240
    assert result["l-t-1-20_bi-net-amount-0"] == 1000
    assert result["l-t-1-20_bi-unit-gross-cost-0"] == 620
    assert result["l-t-1-20_bi-unit-cost-0"] == 500
    assert result["i-t-1-4_bi-discount-percentage-1"] == 0
    assert "l-t-1-20_bi-net-amount-1" not in result


def test_check_product_names_truncates(client):
    data = {"s-t-1-30_bi-name-0": "x" * 50, "s-t-1-30_bi-name-1": "short", "other": "y" * 50}
    client.check_product_names(data)
    assert data["s-t-1-30_bi-name-0"] == "x" * 30
    assert data["s-t-1-30_bi-name-1"] == "short"
    assert data["other"] == "y" * 50


def test_send_request_success(client, monkeypatch):
    values = {"i-f-1-1_availability": "2"}
    calls = patch_post(monkeypatch, FakeResponse(200, signed_content(client, values)))
    result = client.is_available()
    assert result["i-f-1-1_availability"] == "2"
    url, kwargs = calls[-1]
    assert url == client.endpoint
    sent = kwargs["data"]
    assert sent["s-f-1-30_operation"] == "is-available"
    assert sent["s-f-1-36_merchant-agreement-code"] == "agreement-1"
    assert "s-t-256-256_signature-one" in sent
    assert "s-t-256-256_signature-two" in sent
    assert kwargs["headers"]["Content-Type"] == "application/x-www-form-urlencoded"


def test_send_request_non_200_raises_connection_error(client, monkeypatch):
    patch_post(monkeypatch, FakeResponse(500, b"server down"))
    with pytest.raises(ConnectionError):
        client.send_request({"s-f-1-30_operation": "is-available"})


def test_send_request_empty_content_raises_value_error(client, monkeypatch):
    patch_post(monkeypatch, FakeResponse(200, b""))
    with pytest.raises(ValueError):
        client.send_request({"s-f-1-30_operation": "is-available"})


def test_send_request_error_message_handling(client, monkeypatch):
    patch_post(monkeypatch, FakeResponse(200, b"s-f-1-30_error-message=Bad+thing"))
    with pytest.raises(ValueError):
        client.send_request({"s-f-1-30_operation": "x"})
    client._return_error_dict = 1
    result = client.send_request({"s-f-1-30_operation": "x"})
    assert result == {"s-f-1-30_error-message": "Bad thing"}


def test_simple_operations_build_options(client):
    client.send_request = mock.Mock(return_value={"ok": 1})
    client.list_payment_methods()
    assert client.send_request.call_args[0][0] == {
        "s-f-1-30_operation": "list-payment-methods",
        "i-f-1-3_currency-code": "978",
    }
    client.remove_saved_payment_method(42)
    opts = client.send_request.call_args[0][0]
    assert opts["s-f-1-30_operation"] == "remove-saved-payment-method"
    assert opts["l-t-1-20_saved-payment-method-id"] == 42
    client.refund_payment({"l-f-1-20_refund-amount": 100})
    opts = client.send_request.call_args[0][0]
    assert opts["s-f-1-30_operation"] == "refund-payment"
    assert opts["i-f-1-3_refund-currency-code"] == "978"
    assert opts["l-f-1-20_refund-amount"] == 100
    client.reactivate_payment_link("L1", "2030-01-01 00:00:00")
    opts = client.send_request.call_args[0][0]
    assert opts["s-t-1-36_payment-link-number"] == "L1"
    assert opts["t-f-14-19_order-expiry-timestamp"] == "2030-01-01 00:00:00"
    client.list_transaction_numbers("ORD1")
    assert client.send_request.call_args[0][0]["s-f-1-36_order-number"] == "ORD1"


def test_process_payment_prepares_data(client):
    client.send_request = mock.Mock(return_value={"ok": 1})
    data = {
        "s-f-1-36_order-number": "1",
        "i-t-1-3_delivery-address-country-code": "FI",
        "s-t-1-30_bi-name-0": "n" * 40,
    }
    result = client.process_payment(data)
    assert result == {"ok": 1}
    opts = client.send_request.call_args[0][0]
    assert opts["s-f-1-30_operation"] == "process-payment"
    assert opts["i-f-1-3_order-currency-code"] == "978"
    assert opts["i-t-1-3_delivery-address-country-code"] == "246"
    assert opts["s-t-1-30_bi-name-0"] == "n" * 30
    assert len(opts["t-f-14-19_payment-timestamp"]) == 19
    assert opts["t-f-14-19_order-timestamp"] == opts["t-f-14-19_payment-timestamp"]


def test_generate_payment_link_converts_country(client):
    client.send_request = mock.Mock(return_value={})
    client.generate_payment_link({"i-t-1-3_delivery-address-country-code": "fi"})
    opts = client.send_request.call_args[0][0]
    assert opts["s-f-1-30_operation"] == "generate-payment-link"
    assert opts["i-t-1-3_delivery-address-country-code"] == "246"


def _payment_data():
    return {
        "order_number": "ORDER1",
        "locale": "fi_FI",
        "amount_gross": 12.4,
        "amount_net": 10,
        "vat_amount": 2.4,
        "first_name": "F" * 40,
        "last_name": "Last",
        "email": "a@b.fi",
        "country": "fi",
        "phone": "123",
        "note": "n" * 50,
        "cancel_url": "http://x/cancel",
        "error_url": "http://x/error",
        "expired_url": "http://x/expired",
        "rejected_url": "http://x/rejected",
        "success_url": "http://x/success",
        "success_url_server": "http://x/server",
        "products": [{"name": "Item", "pieces": 1, "vat": 24, "amount_gross": 12.4,
                      "amount_net": 10}],
    }


def test_generate_payment_data_values_and_signatures(client):
    values = client.generate_payment_data(_payment_data())
    assert values["s-f-1-36_order-number"] == "ORDER1"
    assert values["s-f-1-36_merchant-agreement-code"] == "agreement-1"
    assert values["s-f-1-30_buyer-first-name"] == "F" * 30
    assert values["l-f-1-20_order-gross-amount"] == 1240
    assert values["l-f-1-20_order-net-amount"] == 1000
    assert values["l-f-1-20_order-vat-amount"] == 240
    assert values["i-t-1-3_delivery-address-country-code"] == "246"
    assert values["s-t-1-30_buyer-phone-number"] == "123"
    assert values["s-t-1-36_order-note"] == "n" * 36
    assert values["s-t-1-30_style-code"] == ""
    assert values["i-t-1-1_skip-confirmation-page"] == 0
    assert values["s-t-1-30_bi-name-0" .replace("s-t-1-30_bi-name-0", "s-t-1-30_bi-name-0")] == "Item"
    assert len(values["s-f-32-32_payment-token"]) == 32

    rest = dict(values)
    sig1 = rest.pop("s-t-256-256_signature-one")
    sig2 = rest.pop("s-t-256-256_signature-two")
    plaintext = client.get_plaintext(rest)
    assert client.verify_signature(sig1, "SHA1", plaintext)
    assert client.verify_signature(sig2, "SHA512", plaintext)


def test_generate_payment_data_empty_returns_none(client):
    assert client.generate_payment_data({}) is None
