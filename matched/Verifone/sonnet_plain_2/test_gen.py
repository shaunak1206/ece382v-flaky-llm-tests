import pytest
from urllib.parse import urlencode

from Crypto.PublicKey import RSA

from verifone.verifone import Verifone


@pytest.fixture(scope="module")
def rsa_key():
    return RSA.generate(1024)


@pytest.fixture
def client(rsa_key):
    return Verifone(
        "agreement-code",
        rsa_key.export_key(),
        rsa_key.publickey().export_key(),
        "shop",
        "1.0",
        test_mode=1,
    )


class FakeResponse(object):
    def __init__(self, status_code=200, content=b""):
        self.status_code = status_code
        self.content = content


def signed_content(client, values):
    """Build a Verifone-like urlencoded response body signed with the client's key."""
    plaintext = client.get_plaintext(values)
    sign1 = client.generate_signature(values, "SHA1").decode()
    sign2 = client.generate_signature(values, "SHA512").decode()
    params = dict(values)
    params["s-t-256-256_signature-one"] = sign1
    params["s-t-256-256_signature-two"] = sign2
    assert plaintext
    return urlencode(params).encode()


def test_endpoints_test_and_production(client):
    assert client.endpoint == "https://epayment.test.point.fi/pw/serverinterface"
    assert client.endpoint2 == "https://epayment.test.point.fi/pw/serverinterface"
    assert client.posturl1 == "https://epayment.test.point.fi/pw/payment"
    client.test_mode = 0
    assert client.endpoint == "https://epayment1.point.fi/pw/serverinterface"
    assert client.endpoint2 == "https://epayment2.point.fi/pw/serverinterface"
    assert client.posturl1 == "https://epayment1.point.fi/pw/payment"
    assert client.posturl2 == "https://epayment2.point.fi/pw/payment"


def test_posturl_test_mode_does_not_ping(client, monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("should not be called")

    monkeypatch.setattr("requests.post", fail)
    assert client.posturl == "https://epayment.test.point.fi/pw/payment"


def test_posturl_falls_back_to_second_node(client, monkeypatch):
    client.test_mode = 0
    responses = [FakeResponse(500), FakeResponse(200)]
    monkeypatch.setattr("requests.post", lambda *a, **k: responses.pop(0))
    assert client.posturl == "https://epayment2.point.fi/pw/payment"


def test_test_mode_setter(client):
    client.test_mode = 0
    assert client.test_mode == 0
    client.test_mode = 1
    assert client.test_mode == 1
    client.test_mode = None
    assert client.test_mode == 0
    with pytest.raises(ValueError):
        client.test_mode = 5


def test_currency_numeric_code(client):
    assert client.currency == "978"
    client.currency = "usd"
    assert client.currency == "840"


def test_currency_setter_validation(client):
    with pytest.raises(ValueError):
        client.currency = ""
    with pytest.raises(ValueError):
        client.currency = "EURO"
    with pytest.raises(ValueError):
        client.currency = "E1R"


def test_check_currency_defaults(client):
    assert client.check_currency("usd") == "USD"
    assert client.check_currency("") == "EUR"
    assert client.check_currency("12") == "EUR"
    assert client.check_currency("E1R") == "EUR"


def test_get_substring_and_format_to_integer(client):
    assert client.get_substring("abcdef", 3) == "abc"
    assert client.get_substring("ab", 3) == "ab"
    assert client.get_substring(12345, 3) == "123"
    assert client.format_to_integer(1.23) == 123
    assert client.format_to_integer(19.99) == 1999
    assert client.format_to_integer(5) == 500


def test_get_plaintext_sorted_and_terminated(client):
    result = client.get_plaintext({"b": 2, "a": "x", "c": "y"})
    assert result == b"a=x;b=2;c=y;"


def test_parse_response_decodes_values(client):
    content = b"a=1&time=2018-08-03+06%3A59%3A52&name=John+Doe"
    assert client.parse_response(content) == {
        "a": "1",
        "time": "2018-08-03 06:59:52",
        "name": "John Doe",
    }


def test_generate_token_format_and_determinism(client):
    token = client.generate_token("order1", "2020-01-01 10:00:00")
    assert len(token) == 32
    assert token == token.upper()
    assert token == client.generate_token("order1", "2020-01-01 10:00:00")
    assert token != client.generate_token("order2", "2020-01-01 10:00:00")


def test_build_product_data(client):
    products = [
        {"name": "x" * 40, "pieces": 2, "vat": 24, "amount_gross": 12.4, "amount_net": 10,
         "unit_cost": 5, "unit_cost_gross": 6.2},
        {"name": "Second", "pieces": 1, "vat": 10, "discount": 5.5},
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
    assert "l-t-1-20_bi-gross-amount-1" not in result


def test_check_product_names_truncates_only_names(client):
    data = {"s-t-1-30_bi-name-0": "a" * 50, "other": "b" * 50}
    client.check_product_names(data)
    assert data["s-t-1-30_bi-name-0"] == "a" * 30
    assert data["other"] == "b" * 50


def test_generate_signature_is_uppercase_hex_and_verifiable(client):
    data = {"a": "1", "b": "2"}
    plaintext = client.get_plaintext(data)
    for sig_type in ("SHA1", "SHA512"):
        signature = client.generate_signature(data, sig_type)
        assert len(signature) == 128
        assert signature == signature.upper()
        assert client.verify_signature(signature, sig_type, plaintext)


def test_generate_signature_wrong_type_raises(client):
    with pytest.raises(ValueError):
        client.generate_signature({"a": "1"}, "MD5")


def test_verify_signature_unknown_type_returns_false(client):
    assert client.verify_signature(b"AA", "MD5", b"text") is False


def test_verify_response_valid_and_tampered(client):
    values = {"i-f-1-1_availability": "2", "other": "value"}
    parsed = client.parse_response(signed_content(client, values))
    assert client.verify_response(parsed) is True

    parsed["other"] = "tampered"
    with pytest.raises(ValueError):
        client.verify_response(parsed)


def test_verify_response_ignores_extra_keys(client):
    values = {"a": "1"}
    parsed = client.parse_response(signed_content(client, values))
    parsed["s-t-1-40_submit"] = "go"
    assert client.verify_response(parsed) is True


def test_is_available_sends_signed_request(client, monkeypatch):
    sent = []

    def fake_post(url, headers=None, data=None):
        if data is None:
            return FakeResponse(200, b"")
        sent.append((url, headers, data))
        return FakeResponse(200, signed_content(client, {"i-f-1-1_availability": "2"}))

    monkeypatch.setattr("requests.post", fake_post)
    result = client.is_available()

    assert result["i-f-1-1_availability"] == "2"
    url, headers, data = sent[0]
    assert url == client.endpoint
    assert headers["Content-Type"] == "application/x-www-form-urlencoded"
    assert data["s-f-1-30_operation"] == "is-available"
    assert data["s-f-1-36_merchant-agreement-code"] == "agreement-code"
    assert data["s-f-1-30_software"] == "shop"
    assert data["s-f-1-10_software-version"] == "1.0"
    assert "s-t-256-256_signature-one" in data
    assert "s-t-256-256_signature-two" in data


def test_send_request_error_cases(client, monkeypatch):
    def make_post(response):
        return lambda url, headers=None, data=None: (
            FakeResponse(200) if data is None else response
        )

    monkeypatch.setattr("requests.post", make_post(FakeResponse(500, b"boom")))
    with pytest.raises(ConnectionError):
        client.send_request({"s-f-1-30_operation": "x"})

    monkeypatch.setattr("requests.post", make_post(FakeResponse(200, b"")))
    with pytest.raises(ValueError):
        client.send_request({"s-f-1-30_operation": "x"})

    error = FakeResponse(200, b"s-f-1-30_error-message=Bad+thing")
    monkeypatch.setattr("requests.post", make_post(error))
    with pytest.raises(ValueError):
        client.send_request({"s-f-1-30_operation": "x"})

    client._return_error_dict = 1
    assert client.send_request({"s-f-1-30_operation": "x"}) == {
        "s-f-1-30_error-message": "Bad thing"
    }


def test_process_payment_prepares_options(client, monkeypatch):
    captured = {}
    monkeypatch.setattr(client, "send_request", lambda options: captured.update(options) or options)

    data = {
        "s-f-1-36_order-number": "A1",
        "i-t-1-3_delivery-address-country-code": "FI",
        "s-t-1-30_bi-name-0": "n" * 45,
    }
    client.process_payment(data)

    assert captured["s-f-1-30_operation"] == "process-payment"
    assert captured["i-f-1-3_order-currency-code"] == "978"
    assert captured["i-t-1-3_delivery-address-country-code"] == "246"
    assert captured["s-t-1-30_bi-name-0"] == "n" * 30
    assert len(captured["t-f-14-19_payment-timestamp"]) == 19
    assert len(captured["t-f-14-19_order-timestamp"]) == 19


def test_process_payment_keeps_given_timestamps(client, monkeypatch):
    monkeypatch.setattr(client, "send_request", lambda options: options)
    data = {
        "t-f-14-19_payment-timestamp": "2020-01-01 00:00:00",
        "t-f-14-19_order-timestamp": "2020-01-02 00:00:00",
    }
    result = client.process_payment(data)
    assert result["t-f-14-19_payment-timestamp"] == "2020-01-01 00:00:00"
    assert result["t-f-14-19_order-timestamp"] == "2020-01-02 00:00:00"


def test_simple_operations_build_expected_options(client, monkeypatch):
    monkeypatch.setattr(client, "send_request", lambda options: options)

    assert client.list_payment_methods() == {
        "s-f-1-30_operation": "list-payment-methods",
        "i-f-1-3_currency-code": "978",
    }
    assert client.remove_saved_payment_method(12) == {
        "s-f-1-30_operation": "remove-saved-payment-method",
        "l-t-1-20_saved-payment-method-id": 12,
    }
    assert client.list_transaction_numbers("ORD") == {
        "s-f-1-30_operation": "list-transaction-numbers",
        "s-f-1-36_order-number": "ORD",
    }
    assert client.get_payment_link_status("L1")["s-t-1-36_payment-link-number"] == "L1"
    reactivated = client.reactivate_payment_link("L1", "2030-01-01 00:00:00")
    assert reactivated["t-f-14-19_order-expiry-timestamp"] == "2030-01-01 00:00:00"
    refund = client.refund_payment({"l-f-1-20_refund-amount": 100})
    assert refund["s-f-1-30_operation"] == "refund-payment"
    assert refund["i-f-1-3_refund-currency-code"] == "978"
    assert refund["l-f-1-20_refund-amount"] == 100


def test_generate_payment_link_converts_country_code(client, monkeypatch):
    monkeypatch.setattr(client, "send_request", lambda options: options)
    result = client.generate_payment_link({"i-t-1-3_delivery-address-country-code": "fi"})
    assert result["s-f-1-30_operation"] == "generate-payment-link"
    assert result["i-t-1-3_delivery-address-country-code"] == "246"
    assert result["i-f-1-3_order-currency-code"] == "978"


def _payment_data():
    return {
        "order_number": "ORDER-1",
        "locale": "fi_FI",
        "amount_gross": 12.5,
        "amount_net": 10.08,
        "vat_amount": 2.42,
        "first_name": "F" * 40,
        "last_name": "Last",
        "email": "a@example.com",
        "cancel_url": "https://shop/cancel",
        "error_url": "https://shop/error",
        "expired_url": "https://shop/expired",
        "rejected_url": "https://shop/rejected",
        "success_url": "https://shop/success",
        "success_url_server": "https://shop/success-server",
        "country": "fi",
        "phone": "123456",
        "note": "n" * 50,
        "products": [
            {"name": "Item", "pieces": 1, "vat": 24, "amount_gross": 12.5, "amount_net": 10.08}
        ],
    }


def test_generate_payment_data_values_and_signatures(client):
    values = client.generate_payment_data(_payment_data())

    assert values["s-f-1-36_merchant-agreement-code"] == "agreement-code"
    assert values["s-f-1-36_order-number"] == "ORDER-1"
    assert values["i-f-1-3_order-currency-code"] == "978"
    assert values["s-f-1-30_buyer-first-name"] == "F" * 30
    assert values["l-f-1-20_order-gross-amount"] == 1250
    assert values["l-f-1-20_order-net-amount"] == 1008
    assert values["l-f-1-20_order-vat-amount"] == 242
    assert values["i-t-1-3_delivery-address-country-code"] == "246"
    assert values["s-t-1-30_buyer-phone-number"] == "123456"
    assert values["s-t-1-36_order-note"] == "n" * 36
    assert values["s-t-1-30_bi-name-0"] == "Item"
    assert values["s-t-1-30_style-code"] == ""
    assert values["i-t-1-1_skip-confirmation-page"] == 0
    assert values["s-f-32-32_payment-token"] == client.generate_token(
        "ORDER-1", values["t-f-14-19_payment-timestamp"]
    )

    signed = dict(values)
    sign1 = signed.pop("s-t-256-256_signature-one")
    sign2 = signed.pop("s-t-256-256_signature-two")
    plaintext = client.get_plaintext(signed)
    assert client.verify_signature(sign1, "SHA1", plaintext)
    assert client.verify_signature(sign2, "SHA512", plaintext)


def test_generate_payment_data_empty_returns_none(client):
    assert client.generate_payment_data({}) is None
