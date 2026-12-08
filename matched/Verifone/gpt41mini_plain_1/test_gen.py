import pytest
import builtins
from datetime import datetime
from unittest.mock import patch, MagicMock, call
import verifone.verifone as verifone
import pycountry

# Sample RSA keys for testing (generated just for testing purpose only)
RSA_PRIVATE_KEY = """-----BEGIN RSA PRIVATE KEY-----
MIIBPAIBAAJBALr+eUNkdsUJ/30bz67B1lS2z0xroaWrxI1dVFq0gc6XtlbCGvhs
JxLkx8de2UF5d6LyiEkIUxw0UPqOVilQ0iUCAwEAAQJBAJrBWiKvVp8u9Urw+hjG
QOqdrhnqchsvnt7pOzz8p7ZSlmLFOPFsGC4cf5v1mXiTQWMZrLy7H7PH4/DyQN5S
NtkCIQD+JhrFE15N3nww5mVwm4Ntyzi3vOg4XA6lyPOOAuDpmYwIhAMCuT+4xRiY
ZTpMvGlQ9iyOTXgOC1r1ZLfTAQvOSwDyeeAiBJkXZi2rEYv4Wq+/yshkJL1hfONr
q0XZDrQlOuTfnm+QIgbgbPoh+aYWrHE9S+eaTe6d6OgbTTS2IWMU3gZJ3mVrsCIQ
DwqRjYhl6rFu+joz+N4TzJ+jYXGQAox1D1vrPOLWteFTA==
-----END RSA PRIVATE KEY-----"""

RSA_PUBLIC_KEY = """-----BEGIN PUBLIC KEY-----
MFwwDQYJKoZIhvcNAQEBBQADSwAwSAJBALr+eUNkdsUJ/30bz67B1lS2z0xroaWr
xI1dVFq0gc6XtlbCGvhsJxLkx8de2UF5d6LyiEkIUxw0UPqOVilQ0iUCAwEAAQ==
-----END PUBLIC KEY-----"""

@pytest.fixture
def verifone_instance():
    return verifone.Verifone(
        agreement_code="AGREEMENT",
        RSA_private_key=RSA_PRIVATE_KEY,
        RSA_verifone_public_key=RSA_PUBLIC_KEY,
        software_name="MySoft",
        version="1.0"
    )

def test_endpoint_and_posturl_properties_in_test_mode(verifone_instance):
    verifone_instance.test_mode = 1
    assert verifone_instance.endpoint == 'https://epayment.test.point.fi/pw/serverinterface'
    assert verifone_instance.endpoint2 == 'https://epayment.test.point.fi/pw/serverinterface'
    assert verifone_instance.posturl1 == 'https://epayment.test.point.fi/pw/payment'
    assert verifone_instance.posturl2 == 'https://epayment.test.point.fi/pw/payment'
    assert verifone_instance.posturl == 'https://epayment.test.point.fi/pw/payment'

def test_endpoint_and_posturl_properties_in_prod_mode_requests_post(monkeypatch, verifone_instance):
    verifone_instance.test_mode = 0

    # mock requests.post to simulate status_code 200 on first posturl1 call
    class Response:
        def __init__(self, status_code=200, content=b"response"):
            self.status_code = status_code
            self.content = content
        def __repr__(self):
            return f"<Response [{self.status_code}]>"

    post_calls = []

    def mock_post(url, *args, **kwargs):
        post_calls.append(url)
        return Response(status_code=200)

    monkeypatch.setattr(verifone.requests, "post", mock_post)

    # posturl property should attempt post to posturl1 and succeed
    assert verifone_instance.posturl == verifone_instance.posturl1
    assert post_calls[0] == verifone_instance.posturl1

def test_endpoint_and_posturl_fallback_to_posturl2(monkeypatch, verifone_instance):
    verifone_instance.test_mode = 0

    # Simulate posturl1 returns 500 and then posturl2 returns 200
    responses = [
        MagicMock(status_code=500, content=b"error1"),
        MagicMock(status_code=200, content=b"ok"),
    ]

    def side_effect(url, *args, **kwargs):
        return responses.pop(0)

    monkeypatch.setattr(verifone.requests, "post", side_effect)

    result = verifone_instance.posturl
    assert result == verifone_instance.posturl2

def test_test_mode_setter_accepts_only_0_and_1(verifone_instance):
    verifone_instance.test_mode = 0
    assert verifone_instance.test_mode == 0

    verifone_instance.test_mode = 1
    assert verifone_instance.test_mode == 1

    with pytest.raises(ValueError):
        verifone_instance.test_mode = 2

def test_currency_property_returns_numeric_correctly(verifone_instance):
    # default is EUR
    assert verifone_instance.currency == pycountry.currencies.get(alpha_3="EUR").numeric

    # Change to USD
    verifone_instance.currency = "usd"
    assert verifone_instance._currency == "USD"
    assert verifone_instance.currency == pycountry.currencies.get(alpha_3="USD").numeric

def test_currency_setter_raises_for_empty_and_bad_length_and_nonalpha(verifone_instance):
    with pytest.raises(ValueError):
        verifone_instance.currency = ""

    with pytest.raises(ValueError):
        verifone_instance.currency = "US"

    with pytest.raises(ValueError):
        verifone_instance.currency = "US1"

def test_check_currency_returns_default_when_bad(monkeypatch, verifone_instance):
    # patch pycountry.currencies.get to return None for bad currency
    monkeypatch.setattr(pycountry.currencies, "get", lambda **kwargs: None)

    # check_currency returns default currency when given bad input
    result = verifone_instance.check_currency("BAD")
    assert result == verifone.Verifone._default_currency

    # Also with invalid length and nonalpha input
    assert verifone_instance.check_currency("1") == verifone.Verifone._default_currency
    assert verifone_instance.check_currency("") == verifone.Verifone._default_currency

def test_generate_token_returns_upper_32_length_token(verifone_instance):
    token = verifone_instance.generate_token("ORDER123", "2024-04-01 12:00:00")
    assert isinstance(token, str)
    assert len(token) == 32
    assert token.upper() == token

def test_get_substring_returns_substring_or_full(verifone_instance):
    s = "abcdefghijklmnopqrstuvwxyz"
    # length 10 returns first 10 chars
    assert verifone_instance.get_substring(s, 10) == s[:10]

    # length longer than string returns full string
    assert verifone_instance.get_substring(s, 30) == s

    # non-str input is converted to string
    assert verifone_instance.get_substring(12345, 10) == "12345"

def test_format_to_integer_works_for_float_and_int(verifone_instance):
    assert verifone_instance.format_to_integer(1.23) == 123
    assert verifone_instance.format_to_integer(10) == 1000
    assert verifone_instance.format_to_integer(0.009) == 0

def test_build_product_data_translates_correctly(verifone_instance):
    data = [{
        'name': 'Product1',
        'pieces': 3,
        'discount': 5.5,
        'vat': 24.0,
        'amount_net': 100.0,
        'amount_gross': 124.0,
        'unit_cost_gross': 41.33,
        'unit_cost': 33.33,
    }, {
        'name': 'A_very_long_product_name_should_be_cut_short_at_30_characters',
        'pieces': 1,
        'vat': 0,
    }]

    product_data = verifone_instance.build_product_data(data)
    # Check keys for first product
    assert product_data['s-t-1-30_bi-name-0'] == 'Product1'
    assert product_data['i-t-1-11_bi-unit-count-0'] == 3
    assert product_data['i-t-1-4_bi-vat-percentage-0'] == 2400
    assert product_data['i-t-1-4_bi-discount-percentage-0'] == 550
    assert product_data['l-t-1-20_bi-net-amount-0'] == 10000
    assert product_data['l-t-1-20_bi-gross-amount-0'] == 12400
    assert product_data['l-t-1-20_bi-unit-gross-cost-0'] == 4133
    assert product_data['l-t-1-20_bi-unit-cost-0'] == 3333

    # Check truncated name for second product
    name2 = product_data['s-t-1-30_bi-name-1']
    assert len(name2) <= 30
    assert name2 == data[1]['name'][:30]
    assert product_data['i-t-1-11_bi-unit-count-1'] == 1
    assert product_data['i-t-1-4_bi-vat-percentage-1'] == 0
    assert product_data['i-t-1-4_bi-discount-percentage-1'] == 0

@patch('verifone.verifone.Verifone.get_plaintext')
@patch('verifone.verifone.PKCS1_v1_5.new')
@patch('verifone.verifone.RSA.importKey')
def test_generate_signature_calls_correctly(mock_import, mock_pkcs1_new, mock_get_plaintext, verifone_instance):
    mock_import.return_value = "RSA_KEY"
    mock_signer = MagicMock()
    mock_signer.sign.return_value = b'\x01'*128
    mock_pkcs1_new.return_value = mock_signer
    mock_get_plaintext.return_value = b'testplaintext'

    sig = verifone_instance.generate_signature({'a':1}, 'SHA1')
    assert isinstance(sig, bytes) or isinstance(sig, (bytes, bytearray)) or isinstance(sig, str)
    # Signature is hexlified and uppercase
    assert sig.upper() == sig
    # It returns a bytes or string hex string
    if isinstance(sig, bytes):
        assert all(c in b'0123456789ABCDEF' for c in sig)

    with pytest.raises(ValueError):
        verifone_instance.generate_signature({'a':1}, 'sha256')

def test_get_plaintext_orders_fields_and_concatenate(verifone_instance):
    data = {'b': '2', 'a': '1', 'c': '3'}
    plaintext = verifone_instance.get_plaintext(data)
    # The order should be alphabetic keys: a,b,c
    assert plaintext.startswith(b'a=1;b=2;c=3;')

    # Also test keys/values with other types
    data = {'num': 10, 'str': 'hello'}
    pt = verifone_instance.get_plaintext(data)
    assert b'num=10;' in pt
    assert b'str=hello;' in pt

def test_parse_response_returns_dict(monkeypatch, verifone_instance):
    # Prepare content bytes string like key=value&key2=value2
    content = b's-f-1-30_operation=process-payment&s-t-1-30_payment-method-code=card'
    parsed = verifone_instance.parse_response(content)
    assert isinstance(parsed, dict)
    assert parsed.get('s-f-1-30_operation') == 'process-payment'
    assert parsed.get('s-t-1-30_payment-method-code') == 'card'

def test_send_request_handles_error_status(monkeypatch, verifone_instance):
    # Mock requests.post to return 404 status
    class Resp:
        status_code = 404
        content = b'Error'

    monkeypatch.setattr(verifone.requests, 'post', lambda *a, **k: Resp())
    with pytest.raises(ConnectionError):
        verifone_instance.send_request({"s-f-1-30_operation": "is-available"})

def test_send_request_handles_empty_content(monkeypatch, verifone_instance):
    class Resp:
        status_code = 200
        content = b''

    monkeypatch.setattr(verifone.requests, 'post', lambda *a, **k: Resp())
    with pytest.raises(ValueError):
        verifone_instance.send_request({"s-f-1-30_operation": "is-available"})

def test_send_request_raises_valueerror_on_error_message(monkeypatch):
    instance = verifone.Verifone(
        agreement_code="AGREEMENT",
        RSA_private_key=RSA_PRIVATE_KEY,
        RSA_verifone_public_key=RSA_PUBLIC_KEY,
        software_name="MySoft",
        version="1.0",
        return_error_dict=0,
    )

    # Compose a response content with error message key
    response_content = b"s-f-1-30_error-message=Some+error+occurred&s-t-256-256_signature-one=AA&s-t-256-256_signature-two=BB"

    class Resp:
        status_code = 200
        content = response_content

    # Patch parse_response to return dict including error message
    def parse_response_mock(_):
        return {
            's-f-1-30_error-message': 'Some error occurred',
            's-t-256-256_signature-one': 'AA',
            's-t-256-256_signature-two': 'BB',
        }

    monkeypatch.setattr(instance, 'parse_response', parse_response_mock)
    monkeypatch.setattr(instance, 'get_endpoint_url', lambda: "http://dummyurl")
    monkeypatch.setattr(verifone.requests, 'post', lambda *a, **k: Resp())

    with pytest.raises(ValueError):
        instance.send_request({"s-f-1-30_operation": "is-available"})

def test_send_request_returns_error_dict_when_flag_set(monkeypatch):
    instance = verifone.Verifone(
        agreement_code="AGREEMENT",
        RSA_private_key=RSA_PRIVATE_KEY,
        RSA_verifone_public_key=RSA_PUBLIC_KEY,
        software_name="MySoft",
        version="1.0",
        return_error_dict=1,
    )

    # Compose a response content with error message key
    response_content = b"s-f-1-30_error-message=Some+error+occurred&s-t-256-256_signature-one=AA&s-t-256-256_signature-two=BB"

    class Resp:
        status_code = 200
        content = response_content

    def parse_response_mock(_):
        return {
            's-f-1-30_error-message': 'Some error occurred',
            's-t-256-256_signature-one': 'AA',
            's-t-256-256_signature-two': 'BB',
        }

    monkeypatch.setattr(instance, 'parse_response', parse_response_mock)
    monkeypatch.setattr(instance, 'get_endpoint_url', lambda: "http://dummyurl")
    monkeypatch.setattr(verifone.requests, 'post', lambda *a, **k: Resp())

    result = instance.send_request({"s-f-1-30_operation": "is-available"})
    assert 's-f-1-30_error-message' in result

@patch('verifone.verifone.Verifone.verify_signature')
def test_verify_response_succeeds_and_raises(monkeypatch, verifone_instance):
    # Setup valid signatures
    data = {
        's-t-256-256_signature-one': 'FF'*64,
        's-t-256-256_signature-two': 'AA'*64,
        'some-key': 'value',
    }
    # Remove keys mock is tested separately, so keep them absent here

    # Patch verify_signature to return True for both
    verifone_instance.verify_signature = MagicMock(side_effect=[True, True])
    assert verifone_instance.verify_response(data) is True

    # Patch verify_signature to fail first signature
    verifone_instance.verify_signature = MagicMock(side_effect=[False, True])
    with pytest.raises(ValueError):
        verifone_instance.verify_response(data)

    # Patch verify_signature to fail second signature
    verifone_instance.verify_signature = MagicMock(side_effect=[True, False])
    with pytest.raises(ValueError):
        verifone_instance.verify_response(data)

def test_verify_signature_returns_boolean(monkeypatch, verifone_instance):
    # Patch RSA.importKey, PKCS1_v1_5.new and signer.verify
    mock_pkcs = MagicMock()
    mock_pkcs.verify.return_value = True
    monkeypatch.setattr(verifone.RSA, 'importKey', lambda key: "imported_key")
    monkeypatch.setattr(verifone.PKCS1_v1_5, 'new', lambda key: mock_pkcs)
    # SHA and SHA512 are classes from Crypto.Hash - pass proper type

    plaintext = b'testplaintext'
    signature = '00' * 64  # hex string of 128 bytes (256 hex digits) would be 128 bytes

    result = verifone_instance.verify_signature(signature, 'SHA1', plaintext)
    assert isinstance(result, bool)

    result = verifone_instance.verify_signature(signature, 'SHA512', plaintext)
    assert isinstance(result, bool)

def test_check_product_names_truncates_long_names(verifone_instance):
    data = {
        "s-t-1-30_bi-name-0": "a" * 50,
        "s-t-1-30_bi-name-1": "shortname",
        "other-key": "value"
    }
    verifone_instance.check_product_names(data)
    assert data["s-t-1-30_bi-name-0"] == "a" * 30
    assert data["s-t-1-30_bi-name-1"] == "shortname"
    assert data["other-key"] == "value"

@pytest.mark.parametrize("method_name, args", [
    ("is_available", ()),
    ("list_payment_methods", ()),
    ("cancel_payment", ({"s-f-1-30_payment-method-code":"code","l-f-1-20_transaction-number":"txn"},)),
    ("list_saved_payment_methods", ({"s-f-1-30_buyer-first-name":"Jon","s-f-1-30_buyer-last-name":"Doe","s-f-1-100_buyer-email-address":"jon@example.com"},)),
    ("remove_saved_payment_method", (12345,)),
    ("refund_payment", ({"l-f-1-20_refund-amount":100,"s-f-1-30_payment-method-code":"code","l-f-1-20_transaction-number":"txn"},)),
    ("process_payment", ({"s-f-1-36_order-number":"ORD123","s-f-1-30_buyer-first-name":"Jon","s-f-1-30_buyer-last-name":"Doe","s-f-1-100_buyer-email-address":"jon@example.com","s-f-1-30_payment-method-code":"pmc"},)),
    ("process_supplementary", ({"l-f-1-20_original-transaction-number":"txn","s-f-1-30_payment-method-code":"code","l-f-1-20_order-gross-amount":234},)),
    ("get_payment_status", ({"s-f-1-30_payment-method-code":"code","l-f-1-20_transaction-number":"txn"},)),
    ("list_transaction_numbers", ("ORD123",)),
    ("generate_payment_link", ({"locale-f-2-5_payment-locale":"en_GB","s-f-1-36_order-number":"ORD123","l-f-1-20_order-gross-amount":1234,"s-f-1-30_buyer-first-name":"Jon","s-f-1-30_buyer-last-name":"Doe","s-f-1-100_buyer-email-address":"jon@example.com"},)),
    ("get_payment_link_status", ("abc123",)),
    ("reactivate_payment_link", ("abc123", "2024-12-31 23:59:59")),
])
def test_methods_call_send_request(monkeypatch, verifone_instance, method_name, args):
    # Patch send_request to monitor call and return a dummy dict
    monkeypatch.setattr(verifone_instance, "send_request", lambda options: {"called_operation": options.get("s-f-1-30_operation", "")})

    method = getattr(verifone_instance, method_name)
    result = method(*args)
    assert isinstance(result, dict)
    # operation in options must match method's expected operation
    expected_operations = {
        "is_available": "is-available",
        "list_payment_methods": "list-payment-methods",
        "cancel_payment": "cancel-payment",
        "list_saved_payment_methods": "list-saved-payment-methods",
        "remove_saved_payment_method": "remove-saved-payment-method",
        "refund_payment": "refund-payment",
        "process_payment": "process-payment",
        "process_supplementary": "process-supplementary",
        "get_payment_status": "get-payment-status",
        "list_transaction_numbers": "list-transaction-numbers",
        "generate_payment_link": "generate-payment-link",
        "get_payment_link_status": "get-payment-link-status",
        "reactivate_payment_link": "reactivate-payment-link",
    }
    assert result["called_operation"] == expected_operations[method_name]

def test_generate_payment_data_basic_fields_and_signatures(monkeypatch, verifone_instance):
    monkeypatch.setattr(verifone_instance, "generate_token", lambda order_no, ts: "TOKEN1234")
    monkeypatch.setattr(verifone_instance, "get_substring", lambda s, l: s if len(s) <= l else s[:l])
    monkeypatch.setattr(verifone_instance, "format_to_integer", lambda n: int(round(n * 100)))
    monkeypatch.setattr(verifone_instance, "build_product_data", lambda products: {'product': 'data'})
    monkeypatch.setattr(verifone_instance, "generate_signature", lambda values, st: f"SIG_{st}")

    data = {
        "order_number": "ORD001",
        "locale": "en_GB",
        "amount_gross": 12.34,
        "amount_net": 10.00,
        "vat_amount": 2.34,
        "first_name": "John",
        "last_name": "Smith",
        "email": "john@example.com",
        "cancel_url": "http://cancel",
        "error_url": "http://error",
        "expired_url": "http://expired",
        "rejected_url": "http://rejected",
        "success_url": "http://success",
        "success_url_server": "http://success_server",
    }

    result = verifone_instance.generate_payment_data(data)
    assert isinstance(result, dict)
    # Token should appear
    assert 's-f-32-32_payment-token' in result
    # Check amounts converted to integer
    assert result['l-f-1-20_order-gross-amount'] == 1234
    assert result['l-f-1-20_order-net-amount'] == 1000
    assert result['l-f-1-20_order-vat-amount'] == 234
    assert result['product'] == 'data'
    # Signatures present
    assert result['s-t-256-256_signature-one'].startswith("SIG_")
    assert result['s-t-256-256_signature-two'].startswith("SIG_")

def test_get_endpoint_url_uses_fallback(monkeypatch, verifone_instance):
    # Force endpoint and endpoint2 responses with different status codes
    responses = [
        MagicMock(status_code=500),
        MagicMock(status_code=200),
    ]

    def mocked_post(url, *args, **kwargs):
        return responses.pop(0)

    monkeypatch.setattr(verifone.requests, 'post', mocked_post)

    url = verifone_instance.get_endpoint_url()
    assert url == verifone_instance.endpoint2

def test_generate_payment_link_country_code_conversion(monkeypatch, verifone_instance):
    data = {"i-t-1-3_delivery-address-country-code": "fi"}
    # Patch pycountry.countries.get
    class Country:
        numeric = "246"
    monkeypatch.setattr(pycountry.countries, "get", lambda **kw: Country())
    monkeypatch.setattr(verifone_instance, "send_request", lambda options: options)

    result = verifone_instance.generate_payment_link(data)
    assert result.get("i-t-1-3_delivery-address-country-code") == "246"


@pytest.mark.parametrize("currency_input, expected_code", [
    ("EUR", pycountry.currencies.get(alpha_3="EUR").numeric),
    ("usd", pycountry.currencies.get(alpha_3="USD").numeric),
])
def test_init_and_currency_property(currency_input, expected_code):
    v = verifone.Verifone(
        agreement_code="AGREEMENT",
        RSA_private_key=RSA_PRIVATE_KEY,
        RSA_verifone_public_key=RSA_PUBLIC_KEY,
        software_name="MySoft",
        version="1.0",
        currency=currency_input,
    )
    assert v._currency == currency_input.upper()
    assert v.currency == expected_code
