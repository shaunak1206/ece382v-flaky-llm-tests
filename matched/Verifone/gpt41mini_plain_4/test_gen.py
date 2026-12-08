import pytest
import builtins
from datetime import datetime
from unittest.mock import patch, MagicMock
import pycountry

from verifone.verifone import Verifone


@pytest.fixture
def sample_keys():
    # Generate simple RSA keys for testing (small keys for speed, not secure)
    from Crypto.PublicKey import RSA
    key = RSA.generate(1024)
    private_key = key.export_key().decode()
    public_key = key.publickey().export_key().decode()
    return private_key, public_key


@pytest.fixture
def verifone_client(sample_keys):
    priv, pub = sample_keys
    client = Verifone(
        agreement_code="AGREE123",
        RSA_private_key=priv,
        RSA_verifone_public_key=pub,
        software_name="TestSoft",
        version="1.0",
        currency="EUR",
        interface_version="5",
        test_mode=0,
        return_error_dict=0,
    )
    return client


def test_currency_property_returns_numeric_for_valid_currency(verifone_client):
    assert verifone_client.currency == pycountry.currencies.get(alpha_3="EUR").numeric


def test_currency_property_raises_value_error_for_invalid_currency(verifone_client):
    verifone_client._currency = "XXX"
    with pytest.raises(ValueError):
        _ = verifone_client.currency


def test_currency_setter_accepts_valid_currency(verifone_client):
    verifone_client.currency = "usd"
    assert verifone_client._currency == "USD"
    # Should update internal _currency to uppercase valid code


def test_currency_setter_rejects_invalid_length(verifone_client):
    with pytest.raises(ValueError):
        verifone_client.currency = "US"  # only 2 letters


def test_currency_setter_rejects_non_alpha(verifone_client):
    with pytest.raises(ValueError):
        verifone_client.currency = "U5D"


def test_currency_setter_rejects_empty_string(verifone_client):
    with pytest.raises(ValueError):
        verifone_client.currency = ""


def test_check_currency_returns_default_for_invalid_input(verifone_client):
    # Test invalid currency inputs fall back to default
    assert verifone_client.check_currency("") == verifone_client._default_currency
    assert verifone_client.check_currency("US") == verifone_client._default_currency
    assert verifone_client.check_currency("123") == verifone_client._default_currency

    # For unknown currency code, force by passing fake
    # patch pycountry.currencies.get to raise KeyError
    with patch("pycountry.currencies.get", side_effect=KeyError):
        assert verifone_client.check_currency("ZZZ") == verifone_client._default_currency


def test_test_mode_setter_accepts_only_0_or_1(verifone_client):
    verifone_client.test_mode = 1
    assert verifone_client.test_mode == 1
    verifone_client.test_mode = 0
    assert verifone_client.test_mode == 0
    verifone_client.test_mode = False
    assert verifone_client.test_mode == 0

    with pytest.raises(ValueError):
        verifone_client.test_mode = 2


def test_get_substring_truncates_and_returns_string(verifone_client):
    s = "a" * 50
    truncated = verifone_client.get_substring(s, 30)
    assert truncated == s[:30]

    # If string shorter than limit, returns unchanged
    short_s = "short"
    assert verifone_client.get_substring(short_s, 10) == short_s

    # If input is not string, should convert to string
    assert verifone_client.get_substring(12345, 10) == "12345"


def test_format_to_integer_rounds_correctly(verifone_client):
    assert verifone_client.format_to_integer(1.23) == 123
    assert verifone_client.format_to_integer(0) == 0
    assert verifone_client.format_to_integer(1.237) == 124  # rounded


def test_build_product_data(verifone_client):
    products = [
        {
            "name": "Product1",
            "pieces": 2,
            "discount": 10.5,
            "vat": 24.0,
            "amount_gross": 100.55,
            "amount_net": 80,
            "unit_cost_gross": 50.5,
            "unit_cost": 40.25,
        },
        {
            "name": "ProductWithVeryLongNameThatExceeds30Chars_Extra",
            "pieces": 1,
            "vat": 12.0,
        }
    ]
    product_data = verifone_client.build_product_data(products)
    # Check keys for first product
    assert product_data["s-t-1-30_bi-name-0"] == "Product1"
    assert product_data["i-t-1-11_bi-unit-count-0"] == 2
    assert product_data["i-t-1-4_bi-discount-percentage-0"] == verifone_client.format_to_integer(10.5)
    assert product_data["i-t-1-4_bi-vat-percentage-0"] == verifone_client.format_to_integer(24.0)
    assert product_data["l-t-1-20_bi-gross-amount-0"] == verifone_client.format_to_integer(100.55)
    assert product_data["l-t-1-20_bi-net-amount-0"] == verifone_client.format_to_integer(80)
    assert product_data["l-t-1-20_bi-unit-gross-cost-0"] == verifone_client.format_to_integer(50.5)
    assert product_data["l-t-1-20_bi-unit-cost-0"] == verifone_client.format_to_integer(40.25)

    # Check that product name is truncated for second product
    assert product_data["s-t-1-30_bi-name-1"] == "ProductWithVeryLongNameThatExce"


def test_generate_token(verifone_client):
    order_no = "ORDER123"
    payment_timestamp = "2023-01-12 12:34:56"
    token = verifone_client.generate_token(order_no, payment_timestamp)
    # Token length fixed to 32, uppercase hex
    assert isinstance(token, str)
    assert len(token) == 32
    assert token.upper() == token


def test_get_plaintext_orders_keys_and_concatenates(verifone_client):
    data = {
        "b": "value2",
        "a": "value1",
    }
    plaintext = verifone_client.get_plaintext(data)
    # Should be b'a=value1;b=value2;'
    assert plaintext == b"a=value1;b=value2;"


def test_generate_signature_and_verify_signature(verifone_client):
    sample_data = {"a": "1", "b": "2"}
    sig_sha1 = verifone_client.generate_signature(sample_data, "SHA1")
    sig_sha512 = verifone_client.generate_signature(sample_data, "SHA512")
    assert len(sig_sha1) > 0
    assert len(sig_sha512) > 0

    plaintext = verifone_client.get_plaintext(sample_data)
    assert verifone_client.verify_signature(sig_sha1, "SHA1", plaintext)
    assert verifone_client.verify_signature(sig_sha512, "SHA512", plaintext)

    with pytest.raises(ValueError):
        verifone_client.generate_signature(sample_data, "WRONG")


def test_parse_response_returns_dict(verifone_client):
    # Simulate response content bytes of URL encoded parameters
    content = b"key1=value1&key2=value+with+spaces&key3=value%3Dwith%3Dequal"
    parsed = verifone_client.parse_response(content)
    assert parsed["key1"] == "value1"
    assert parsed["key2"] == "value with spaces"
    assert parsed["key3"] == "value=with=equal"


@patch("verifone.verifone.requests.post")
def test_get_endpoint_url_uses_first_url_on_200(mock_post, verifone_client):
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_post.return_value = mock_response

    url = verifone_client.get_endpoint_url()
    assert url == verifone_client.endpoint
    mock_post.assert_called_once_with(verifone_client.endpoint)


@patch("verifone.verifone.requests.post")
def test_get_endpoint_url_tries_second_url_on_first_fail(mock_post, verifone_client):
    mock_response1 = MagicMock()
    mock_response1.status_code = 500
    mock_response2 = MagicMock()
    mock_response2.status_code = 200
    mock_post.side_effect = [mock_response1, mock_response2]

    url = verifone_client.get_endpoint_url()
    assert url == verifone_client.endpoint2
    assert mock_post.call_count == 2


@patch("verifone.verifone.Verifone.get_endpoint_url")
@patch("verifone.verifone.requests.post")
def test_send_request_success(mock_post, mock_get_endpoint_url, verifone_client):
    mock_get_endpoint_url.return_value = "http://test.url/endpoint"

    mock_response = MagicMock()
    mock_response.status_code = 200
    # Compose a sample response content with expected params and signatures
    content = "s-t-256-256_signature-one=deadbeef&s-t-256-256_signature-two=cafebabe"
    mock_response.content = content.encode()

    mock_post.return_value = mock_response

    # Patch verify_response and verify_signature to avoid real signature checks
    with patch.object(verifone_client, "verify_response", return_value=True) as mock_verify_response:
        options = {"s-f-1-30_operation": "test-op"}
        # patch generate_signature to sane values to pass verification
        with patch.object(verifone_client, "generate_signature", return_value=b"DEADBEEFDEADBEEF"):
            ret = verifone_client.send_request(options)
            assert isinstance(ret, dict)
            mock_post.assert_called_once()
            mock_verify_response.assert_called_once()


@patch("verifone.verifone.Verifone.get_endpoint_url")
@patch("verifone.verifone.requests.post")
def test_send_request_raises_connection_error_on_bad_status(mock_post, mock_get_endpoint_url, verifone_client):
    mock_get_endpoint_url.return_value = "http://test.url/endpoint"
    mock_response = MagicMock()
    mock_response.status_code = 500
    mock_response.content = b"error"
    mock_post.return_value = mock_response

    with pytest.raises(ConnectionError):
        verifone_client.send_request({})


@patch("verifone.verifone.Verifone.get_endpoint_url")
@patch("verifone.verifone.requests.post")
def test_send_request_raises_value_error_on_empty_content(mock_post, mock_get_endpoint_url, verifone_client):
    mock_get_endpoint_url.return_value = "http://test.url/endpoint"
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.content = b""
    mock_post.return_value = mock_response

    with pytest.raises(ValueError):
        verifone_client.send_request({})


@patch("verifone.verifone.Verifone.send_request")
def test_is_available_calls_send_request(mock_send, verifone_client):
    verifone_client.is_available()
    mock_send.assert_called_once_with({"s-f-1-30_operation": "is-available"})


@patch("verifone.verifone.Verifone.send_request")
def test_list_payment_methods_calls_send_request_with_currency(mock_send, verifone_client):
    verifone_client.list_payment_methods()
    args = mock_send.call_args[0][0]
    assert args["s-f-1-30_operation"] == "list-payment-methods"
    assert "i-f-1-3_currency-code" in args


@patch("verifone.verifone.Verifone.send_request")
def test_cancel_payment_merges_data_and_calls_send_request(mock_send, verifone_client):
    data = {"s-f-1-30_payment-method-code": "PM", "l-f-1-20_transaction-number": "123"}
    verifone_client.cancel_payment(data)
    args = mock_send.call_args[0][0]
    assert args["s-f-1-30_operation"] == "cancel-payment"
    assert args["s-f-1-30_payment-method-code"] == "PM"
    assert args["l-f-1-20_transaction-number"] == "123"


@patch("verifone.verifone.Verifone.send_request")
def test_list_saved_payment_methods_merges_data_and_calls_send_request(mock_send, verifone_client):
    data = {"s-f-1-30_buyer-first-name": "John"}
    verifone_client.list_saved_payment_methods(data)
    args = mock_send.call_args[0][0]
    assert args["s-f-1-30_operation"] == "list-saved-payment-methods"
    assert args["s-f-1-30_buyer-first-name"] == "John"


@patch("verifone.verifone.Verifone.send_request")
def test_remove_saved_payment_method_sends_request_with_correct_id(mock_send, verifone_client):
    verifone_client.remove_saved_payment_method(12345)
    args = mock_send.call_args[0][0]
    assert args["s-f-1-30_operation"] == "remove-saved-payment-method"
    assert args["l-t-1-20_saved-payment-method-id"] == 12345


@patch("verifone.verifone.Verifone.send_request")
def test_refund_payment_merges_data_and_calls_send_request_with_currency(mock_send, verifone_client):
    data = {"l-f-1-20_refund-amount": 1000}
    verifone_client.refund_payment(data)
    args = mock_send.call_args[0][0]
    assert args["s-f-1-30_operation"] == "refund-payment"
    assert "i-f-1-3_refund-currency-code" in args
    assert args["l-f-1-20_refund-amount"] == 1000


@patch("verifone.verifone.Verifone.send_request")
def test_process_payment_converts_country_and_check_product_names_called(mock_send, verifone_client):
    data = {
        "s-f-1-30_order-number": "ORDER123",
        "s-f-1-30_payment-method-code": "CARD",
        "i-t-1-3_delivery-address-country-code": "FI",
    }
    # We patch pycountry.countries.get here to return a dummy country with numeric code '246'
    with patch("pycountry.countries.get") as mock_countries_get:
        class DummyCountry:
            numeric = "246"
        mock_countries_get.return_value = DummyCountry()
        with patch.object(verifone_client, "check_product_names") as mock_check:
            verifone_client.process_payment(data)
            mock_check.assert_called_once_with(data)
            # country code in data converted to numeric code string
            assert data["i-t-1-3_delivery-address-country-code"] == "246"


@patch("verifone.verifone.Verifone.send_request")
def test_generate_payment_link_converts_country_code_and_calls_send_request(mock_send, verifone_client):
    data = {
        "s-f-1-36_order-number": "ORDER123",
        "i-t-1-3_delivery-address-country-code": "FI",
    }
    with patch("pycountry.countries.get") as mock_countries_get:
        class DummyCountry:
            numeric = "246"
        mock_countries_get.return_value = DummyCountry()
        verifone_client.generate_payment_link(data)
        assert data["i-t-1-3_delivery-address-country-code"] == "246"
        mock_send.assert_called_once()


def test_build_product_data_handles_empty_list(verifone_client):
    result = verifone_client.build_product_data([])
    assert result == {}


@patch("verifone.verifone.Verifone.send_request")
def test_process_supplementary_merges_data_and_calls_send_request(mock_send, verifone_client):
    data = {"l-f-1-20_original-transaction-number": "111"}
    verifone_client.process_supplementary(data)
    args = mock_send.call_args[0][0]
    assert args["s-f-1-30_operation"] == "process-supplementary"
    assert "i-f-1-3_order-currency-code" in args
    assert args["l-f-1-20_original-transaction-number"] == "111"


@patch("verifone.verifone.Verifone.send_request")
def test_get_payment_status_merges_data_and_calls_send_request(mock_send, verifone_client):
    data = {"s-f-1-30_payment-method-code": "PM", "l-f-1-20_transaction-number": "123"}
    verifone_client.get_payment_status(data)
    args = mock_send.call_args[0][0]
    assert args["s-f-1-30_operation"] == "get-payment-status"
    assert args["s-f-1-30_payment-method-code"] == "PM"


@patch("verifone.verifone.Verifone.send_request")
def test_list_transaction_numbers_calls_send_request_with_order_number(mock_send, verifone_client):
    order_number = "ORD-001"
    verifone_client.list_transaction_numbers(order_number)
    args = mock_send.call_args[0][0]
    assert args["s-f-1-30_operation"] == "list-transaction-numbers"
    assert args["s-f-1-36_order-number"] == order_number


def test_verify_response_raises_for_invalid_signature(verifone_client):
    data = {
        "s-t-256-256_signature-one": "00"*64,
        "s-t-256-256_signature-two": "00"*64,
        "some_key": "some_val"
    }
    # Patch verify_signature to return False to trigger exception
    with patch.object(verifone_client, "verify_signature", return_value=False):
        with pytest.raises(ValueError):
            verifone_client.verify_response(data)


def test_verify_response_removes_unwanted_keys_and_verifies(verifone_client):
    data = {
        "s-t-256-256_signature-one": "DEADBEEF"*16,
        "s-t-256-256_signature-two": "CAFEBABE"*16,
        "s-t-1-40_shop-receipt__phase": "phase1",
        "s-t-1-40_shop-order__phase": "phase2",
        "s-t-1-40_submit": "submitval",
        "somekey": "someval"
    }
    # Patch verify_signature to return True to pass verification
    with patch.object(verifone_client, "verify_signature", return_value=True):
        assert verifone_client.verify_response(data) is True


def test_posturl_property_test_mode_returns_test_url(verifone_client):
    verifone_client.test_mode = 1
    assert verifone_client.posturl == "https://epayment.test.point.fi/pw/payment"


@patch("verifone.verifone.requests.post")
def test_posturl_property_uses_posturl2_if_posturl1_fails(mock_post, verifone_client):
    verifone_client.test_mode = 0
    mock_response1 = MagicMock()
    mock_response1.status_code = 500
    mock_response2 = MagicMock()
    mock_response2.status_code = 200
    mock_post.side_effect = [mock_response1, mock_response2]
    result_url = verifone_client.posturl
    assert result_url == verifone_client.posturl2
    assert mock_post.call_count == 2


@patch("verifone.verifone.requests.post")
def test_posturl_property_returns_posturl1_if_status_ok(mock_post, verifone_client):
    verifone_client.test_mode = 0
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_post.return_value = mock_response
    result_url = verifone_client.posturl
    assert result_url == verifone_client.posturl1
    mock_post.assert_called_once_with(verifone_client.posturl1)

