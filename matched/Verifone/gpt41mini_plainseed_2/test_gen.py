import pytest
from verifone.verifone import Verifone
import pycountry
from unittest.mock import patch, MagicMock
from datetime import datetime
import binascii


# Sample keys for tests (generated; these are not secure keys)
RSA_PRIVATE_KEY = """-----BEGIN RSA PRIVATE KEY-----
MIICXAIBAAKBgQDC79+Rk1d04kO/6D6Z2143NtjsJKPKB8wZlMq+tNc/MusFLr5C
n/Z1lZXb4H1Fw9lzCmkf7g4Ik21nDadcJcFJzWTlh8yp7RyiFH+w4iG9I5nL1nJu
p9GYjbF7Qy1kU16N5OsFv9lKJEyvIilNyveb8jJfaEjwFEg3xcp2ImTcNQIDAQAB
AoGAXu7h5+57PaHomP6xXy6OsUtuGcEgCZP29aijvMGjPzrXfUb7z0f49srfvJws
rbQHx2U1/J6U8+ZQ2arJjwA6O3rK9YO87PxHWz66sreARqE1Fmn3FbZWKj1kfl3h
dPlQkIaSqDCUuLiH+zakZPM2lBRjApHFTDmOtDouIqfBzXkCQQDoVTmIqbd8akPj
eZzY6HXhr7lW4zVQIR2DE77cROwTrWCaLPowxqRAwHZ/cTE7lRVgCr5PtqMlB22p
WkfwFwSfAkEA1xpvY0dGpZMqzRG/b8z80fJ6HlIp5+hphv60gnMlFi1Hj6uvPOA0
QYyrl3dQYZTILe2luNQnKERNB+/L1aOOcQJAZlOKQ0TE48vGgpj+62TzuTQlzTpP
Wawk+cKO+7rhE1aJ+/EaSNaCaE5tZnQAdE9hjoC4usOtRagRGLNv/XgvpQJBAJTA
v12WEijSoLvO2lUu0iV+wYfvqD2kuvbMEUpIjCWNrDsGca7maV+wCGS7+nQI+EjP
8srnJ2TJ7RI0YDytnaECQFim74B0U7BCxNwdqpHW+SAdx/RhxReCe3BJOJpTNOI6
4aauEr1G8rM3ZP2ZrCaCMqtVUG0HZM0X68c3eQcmodY=
-----END RSA PRIVATE KEY-----"""

RSA_VERIFONE_PUBLIC_KEY = """-----BEGIN PUBLIC KEY-----
MIGeMA0GCSqGSIb3DQEBAQUAA4GMADCBiAKBgQDC79+Rk1d04kO/6D6Z2143Ntjs
JKPKB8wZlMq+tNc/MusFLr5Cn/Z1lZXb4H1Fw9lzCmkf7g4Ik21nDadcJcFJzWTl
h8yp7RyiFH+w4iG9I5nL1nJup9GYjbF7Qy1kU16N5OsFv9lKJEyvIilNyveb8jJf
aEjwFEg3xcp2ImTcNQIDAQAB
-----END PUBLIC KEY-----"""


@pytest.fixture
def verifone_instance():
    return Verifone(
        agreement_code="test-agreement",
        RSA_private_key=RSA_PRIVATE_KEY,
        RSA_verifone_public_key=RSA_VERIFONE_PUBLIC_KEY,
        software_name="TestShop",
        version="1.0",
        currency="EUR"
    )


def test_init_defaults_and_attributes(verifone_instance):
    v = verifone_instance
    assert v._agreement_code == "test-agreement"
    assert v._software_name == "TestShop"
    assert v._version == "1.0"
    assert v._interface_version == "5"  # default value
    assert v._currency == "EUR"
    assert v._test_mode == 0
    assert v._return_error_dict == 0


def test_currency_property_and_setter_accepts_valid_currency(verifone_instance):
    v = verifone_instance
    # EUR numeric code is '978'
    assert v.currency == pycountry.currencies.get(alpha_3='EUR').numeric
    v.currency = "usd"
    assert v._currency == "USD"
    assert v.currency == pycountry.currencies.get(alpha_3='USD').numeric


def test_currency_property_raises_on_invalid_currency(verifone_instance):
    v = verifone_instance
    v._currency = "XXX"
    with pytest.raises(ValueError):
        _ = v.currency


def test_currency_setter_raises_on_invalid_inputs(verifone_instance):
    v = verifone_instance

    with pytest.raises(ValueError):
        v.currency = ""
    with pytest.raises(ValueError):
        v.currency = "AB"
    with pytest.raises(ValueError):
        v.currency = "12A"
    with pytest.raises(ValueError):
        v.currency = "ABCX"
    with pytest.raises(ValueError):
        v.currency = "123"


def test_check_currency_returns_uppercase_or_default(verifone_instance):
    v = verifone_instance

    # Valid currency returns uppercase
    assert v.check_currency("usd") == "USD"
    # Invalid currency returns default
    assert v.check_currency("$$$") == v._default_currency
    assert v.check_currency("") == v._default_currency
    assert v.check_currency(None) == v._default_currency


def test_test_mode_property_and_setter(verifone_instance):
    v = verifone_instance
    assert v.test_mode == 0

    v.test_mode = 1
    assert v.test_mode == 1

    v.test_mode = 0
    assert v.test_mode == 0

    with pytest.raises(ValueError):
        v.test_mode = 5


@pytest.mark.parametrize("test_mode,expected_endpoint", [
    (0, "https://epayment1.point.fi/pw/serverinterface"),
    (1, "https://epayment.test.point.fi/pw/serverinterface"),
])
def test_endpoint_property(test_mode, expected_endpoint):
    v = Verifone(
        "agreement",
        RSA_PRIVATE_KEY,
        RSA_VERIFONE_PUBLIC_KEY,
        "soft",
        "ver",
        test_mode=test_mode
    )
    assert v.endpoint == expected_endpoint


@pytest.mark.parametrize("test_mode,expected_endpoint2", [
    (0, "https://epayment2.point.fi/pw/serverinterface"),
    (1, "https://epayment.test.point.fi/pw/serverinterface"),
])
def test_endpoint2_property(test_mode, expected_endpoint2):
    v = Verifone(
        "agreement",
        RSA_PRIVATE_KEY,
        RSA_VERIFONE_PUBLIC_KEY,
        "soft",
        "ver",
        test_mode=test_mode
    )
    assert v.endpoint2 == expected_endpoint2


def test_posturl_properties_based_on_test_mode():
    v_test = Verifone(
        "agreement",
        RSA_PRIVATE_KEY,
        RSA_VERIFONE_PUBLIC_KEY,
        "soft",
        "ver",
        test_mode=1
    )
    assert v_test.posturl1 == "https://epayment.test.point.fi/pw/payment"
    assert v_test.posturl2 == "https://epayment.test.point.fi/pw/payment"
    assert v_test.posturl == "https://epayment.test.point.fi/pw/payment"

    v_prod = Verifone(
        "agreement",
        RSA_PRIVATE_KEY,
        RSA_VERIFONE_PUBLIC_KEY,
        "soft",
        "ver",
        test_mode=0
    )
    assert v_prod.posturl1 == "https://epayment1.point.fi/pw/payment"
    assert v_prod.posturl2 == "https://epayment2.point.fi/pw/payment"


@patch("verifone.verifone.requests.post")
def test_posturl_uses_posturl2_if_posturl1_returns_bad_status(mock_post):
    v = Verifone(
        "agreement",
        RSA_PRIVATE_KEY,
        RSA_VERIFONE_PUBLIC_KEY,
        "soft",
        "ver",
        test_mode=0
    )
    # First post returns 500 status
    mock_resp_1 = MagicMock()
    mock_resp_1.status_code = 500
    mock_resp_1.content = b"error"

    # Second post returns 200 status
    mock_resp_2 = MagicMock()
    mock_resp_2.status_code = 200
    mock_resp_2.content = b"ok"

    mock_post.side_effect = [mock_resp_1, mock_resp_2]

    url = v.posturl

    assert url == v.posturl2
    assert mock_post.call_count == 2


@patch("verifone.verifone.requests.post")
def test_posturl_returns_posturl1_if_status_200(mock_post):
    v = Verifone(
        "agreement",
        RSA_PRIVATE_KEY,
        RSA_VERIFONE_PUBLIC_KEY,
        "soft",
        "ver",
        test_mode=0
    )

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_post.return_value = mock_resp

    url = v.posturl
    assert url == v.posturl1
    mock_post.assert_called_once_with(v.posturl1)


def test_get_substring_truncates_and_accepts_non_string(verifone_instance):
    v = verifone_instance
    s = "1234567890"
    assert v.get_substring(s, 5) == "12345"
    # shorter stays intact
    assert v.get_substring(s, 20) == s
    # int converts to string first
    assert v.get_substring(1234567890, 5) == "12345"


def test_format_to_integer_works(verifone_instance):
    v = verifone_instance
    assert v.format_to_integer(1.234) == 123
    assert v.format_to_integer(5) == 500
    assert v.format_to_integer(2.3456) == 235


def test_build_product_data_with_various_fields(verifone_instance):
    v = verifone_instance
    products = [
        {
            'name': 'ProductNameThatIsWayTooLongToFitInThirtyChars',
            'pieces': 2,
            'discount': 1.23,
            'vat': 24.00,
            'amount_net': 12.34,
            'amount_gross': 15.67,
            'unit_cost_gross': 7.83,
            'unit_cost': 6.45
        }
    ]
    product_data = v.build_product_data(products)
    assert product_data['s-t-1-30_bi-name-0'] == 'ProductNameThatIsWayTooLongToF'  # truncated
    assert product_data['i-t-1-11_bi-unit-count-0'] == 2
    assert product_data['i-t-1-4_bi-vat-percentage-0'] == v.format_to_integer(24.00)
    assert product_data['i-t-1-4_bi-discount-percentage-0'] == v.format_to_integer(1.23)
    assert product_data['l-t-1-20_bi-net-amount-0'] == v.format_to_integer(12.34)
    assert product_data['l-t-1-20_bi-gross-amount-0'] == v.format_to_integer(15.67)
    assert product_data['l-t-1-20_bi-unit-gross-cost-0'] == v.format_to_integer(7.83)
    assert product_data['l-t-1-20_bi-unit-cost-0'] == v.format_to_integer(6.45)


def test_generate_token_and_uppercase(verifone_instance):
    v = verifone_instance
    order_no = "order123"
    timestamp = "2024-01-01 12:00:00"
    token = v.generate_token(order_no, timestamp)
    assert isinstance(token, str)
    assert len(token) == 32
    assert token.isupper()


def test_get_plaintext_produces_sorted_semicolon_string(verifone_instance):
    v = verifone_instance
    data = {'b': 2, 'a': 1}
    plaintext = v.get_plaintext(data)
    # Should be b=a=1;b=2; format
    assert plaintext.startswith(b'a=1;b=2;')


@patch("verifone.verifone.RSA.importKey")
@patch("verifone.verifone.PKCS1_v1_5.new")
def test_generate_signature_sha1_and_sha512_calls(mock_signer_new, mock_import_key, verifone_instance):
    v = verifone_instance
    mock_key = MagicMock()
    mock_import_key.return_value = mock_key
    mock_signer = MagicMock()
    mock_signer.sign.return_value = b"sigbytes"
    mock_signer_new.return_value = mock_signer

    data = {'param': 'value'}

    # SHA1 signature
    sig1 = v.generate_signature(data, "SHA1")
    mock_import_key.assert_called()
    mock_signer.sign.assert_called()
    assert isinstance(sig1, bytes) or isinstance(sig1, bytes) or len(sig1) > 0

    # SHA512 signature
    sig2 = v.generate_signature(data, "SHA512")
    assert sig2 != sig1

    with pytest.raises(ValueError):
        v.generate_signature(data, "bad_alg")


def test_parse_response_produces_correct_dict(verifone_instance):
    v = verifone_instance
    content = b"key1=value1&key2=value+with+spaces%26symbols"
    result = v.parse_response(content)
    assert result['key1'] == "value1"
    assert result['key2'] == "value with spaces&symbols"


@patch("verifone.verifone.Verifone.send_request")
def test_is_available_calls_send_request(mock_send_request, verifone_instance):
    v = verifone_instance
    v.is_available()
    mock_send_request.assert_called_once()
    args = mock_send_request.call_args[0][0]
    assert args['s-f-1-30_operation'] == "is-available"


@patch("verifone.verifone.Verifone.send_request")
def test_list_payment_methods_calls_send_request(mock_send_request, verifone_instance):
    v = verifone_instance
    v.list_payment_methods()
    mock_send_request.assert_called_once()
    args = mock_send_request.call_args[0][0]
    assert args['s-f-1-30_operation'] == "list-payment-methods"
    assert 'i-f-1-3_currency-code' in args


@patch("verifone.verifone.Verifone.send_request")
def test_cancel_payment_merges_data_and_calls(mock_send_request, verifone_instance):
    v = verifone_instance
    data = {"s-f-1-30_payment-method-code": "code", "l-f-1-20_transaction-number": "txn123"}
    v.cancel_payment(data)
    mock_send_request.assert_called_once()
    args = mock_send_request.call_args[0][0]
    assert args['s-f-1-30_operation'] == "cancel-payment"
    assert args['s-f-1-30_payment-method-code'] == "code"


@patch("verifone.verifone.Verifone.send_request")
def test_list_saved_payment_methods_merges_data_and_calls(mock_send_request, verifone_instance):
    v = verifone_instance
    data = {"s-f-1-30_buyer-first-name": "fname"}
    v.list_saved_payment_methods(data)
    mock_send_request.assert_called_once()
    args = mock_send_request.call_args[0][0]
    assert args['s-f-1-30_operation'] == "list-saved-payment-methods"
    assert args['s-f-1-30_buyer-first-name'] == "fname"


@patch("verifone.verifone.Verifone.send_request")
def test_remove_saved_payment_method_calls_with_payment_id(mock_send_request, verifone_instance):
    v = verifone_instance
    v.remove_saved_payment_method(123)
    mock_send_request.assert_called_once()
    args = mock_send_request.call_args[0][0]
    assert args['s-f-1-30_operation'] == "remove-saved-payment-method"
    assert args['l-t-1-20_saved-payment-method-id'] == 123


@patch("verifone.verifone.Verifone.send_request")
def test_refund_payment_merges_data_and_calls(mock_send_request, verifone_instance):
    v = verifone_instance
    data = {"l-f-1-20_refund-amount": 100}
    v.refund_payment(data)
    mock_send_request.assert_called_once()
    args = mock_send_request.call_args[0][0]
    assert args['s-f-1-30_operation'] == "refund-payment"
    assert 'i-f-1-3_refund-currency-code' in args
    assert args['l-f-1-20_refund-amount'] == 100


@patch("verifone.verifone.Verifone.send_request")
def test_process_payment_sets_timestamps_and_calls_send_request(mock_send_request, verifone_instance):
    v = verifone_instance
    data = {
        "s-f-1-36_order-number": "o123",
        "s-f-1-30_buyer-first-name": "John",
        "s-f-1-30_buyer-last-name": "Doe",
        "s-f-1-100_buyer-email-address": "john@example.com",
        "s-f-1-30_payment-method-code": "code123",
        "s-t-1-30_bi-name-0": "prod1"
    }
    v.process_payment(data)
    mock_send_request.assert_called_once()
    called_data = mock_send_request.call_args[0][0]
    assert called_data['s-f-1-30_operation'] == "process-payment"
    assert "t-f-14-19_payment-timestamp" in called_data
    assert "t-f-14-19_order-timestamp" in called_data


@patch("verifone.verifone.Verifone.send_request")
def test_generate_payment_link_handles_country_code_alpha(mock_send_request, verifone_instance):
    v = verifone_instance
    data = {
        "i-t-1-3_delivery-address-country-code": "FI",
        "s-f-1-36_order-number": "order123",
        "locale-f-2-5_payment-locale": "fi_FI"
    }
    # Use side effect to observe update of country code to numeric
    original_numeric = pycountry.countries.get(alpha_2="FI").numeric

    def side_effect(options):
        # Should replace alpha_2 by numeric
        assert options['i-t-1-3_delivery-address-country-code'] == original_numeric
        return {"response": "ok"}

    mock_send_request.side_effect = side_effect
    v.generate_payment_link(data)


@patch("verifone.verifone.requests.post")
def test_get_endpoint_url_switches_to_endpoint2_on_error(mock_post, verifone_instance):
    v = verifone_instance
    mock_resp_fail = MagicMock()
    mock_resp_fail.status_code = 500
    mock_resp_succ = MagicMock()
    mock_resp_succ.status_code = 200
    mock_post.side_effect = [mock_resp_fail, mock_resp_succ]

    url = v.get_endpoint_url()
    assert url == v.endpoint2
    assert mock_post.call_count == 2


@patch("verifone.verifone.requests.post")
def test_get_endpoint_url_returns_endpoint_if_ok(mock_post, verifone_instance):
    v = verifone_instance
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_post.return_value = mock_resp

    url = v.get_endpoint_url()
    assert url == v.endpoint


@patch("verifone.verifone.Verifone.verify_signature")
@patch("verifone.verifone.Verifone.get_plaintext")
def test_verify_response_calls_verifications(mock_plaintext, mock_verify_sig, verifone_instance):
    v = verifone_instance
    data = {
        's-t-256-256_signature-one': "AA"*64,
        's-t-256-256_signature-two': "BB"*64,
    }
    # Add extra keys to be trimmed
    data['s-t-1-40_shop-receipt__phase'] = "phase"
    data['s-t-1-40_submit'] = "submit"

    def get_plaintext_side(values):
        return b"plaintext"

    mock_plaintext.side_effect = get_plaintext_side
    mock_verify_sig.return_value = True

    assert v.verify_response(data)


@patch("verifone.verifone.Verifone.verify_signature")
@patch("verifone.verifone.Verifone.get_plaintext")
def test_verify_response_fails_if_signature_bad(mock_plaintext, mock_verify_sig, verifone_instance):
    v = verifone_instance
    data = {
        's-t-256-256_signature-one': "AA"*64,
        's-t-256-256_signature-two': "BB"*64,
    }

    mock_plaintext.return_value = b"plaintext"
    # First signature fails
    mock_verify_sig.side_effect = [False, True]
    with pytest.raises(ValueError):
        v.verify_response(data)

    # Now first passes but second fails
    mock_verify_sig.side_effect = [True, False]
    with pytest.raises(ValueError):
        v.verify_response(data)


@patch("verifone.verifone.Verifone.verify_response")
@patch("verifone.verifone.requests.post")
@patch("verifone.verifone.Verifone.generate_signature")
def test_send_request_success_and_error_conditions(mock_gen_sig, mock_post, mock_verify_response, verifone_instance):
    v = verifone_instance

    mock_gen_sig.return_value = b"sig"
    mock_verify_response.return_value = True

    # Case: HTTP status not 200
    resp_fail = MagicMock()
    resp_fail.status_code = 500
    resp_fail.content = b"error content"
    mock_post.return_value = resp_fail

    with pytest.raises(ConnectionError):
        v.send_request({"s-f-1-30_operation": "test-op"})

    # Case: empty content with 200 status
    resp_empty = MagicMock()
    resp_empty.status_code = 200
    resp_empty.content = b""
    mock_post.return_value = resp_empty

    with pytest.raises(ValueError):
        v.send_request({"s-f-1-30_operation": "test-op"})

    # Case: content contains error message -> return dict if _return_error_dict == 1
    resp_error = MagicMock()
    resp_error.status_code = 200
    resp_error.content = b"s-f-1-30_error-message=Error+here"
    mock_post.return_value = resp_error
    v._return_error_dict = 1
    result = v.send_request({"s-f-1-30_operation": "test-op"})
    assert "s-f-1-30_error-message" in result

    # Case: content contains error message but _return_error_dict == 0 -> raise ValueError
    v._return_error_dict = 0
    with pytest.raises(ValueError):
        v.send_request({"s-f-1-30_operation": "test-op"})


@pytest.mark.parametrize("signature_type", ["SHA1", "SHA512"])
def test_verify_signature_returns_boolean(verifone_instance, signature_type):
    v = verifone_instance
    data = {"param": "value"}
    plaintext = v.get_plaintext(data)
    # generate actual signature for testing verification
    signature = v.generate_signature(data, signature_type)

    # verify_signature should return True (use correct signature)
    result = v.verify_signature(signature.decode(), signature_type, plaintext)
    assert result is True

    # verify_signature with invalid signature returns False
    fake_sig = "00" * (len(signature)//2)
    result_false = v.verify_signature(fake_sig, signature_type, plaintext)
    assert result_false is False


def test_check_product_names_truncates_values(verifone_instance):
    v = verifone_instance
    data = {
        "s-t-1-30_bi-name-0": "A"*40,
        "s-t-1-30_bi-name-1": "ShortName"
    }
    v.check_product_names(data)
    assert len(data["s-t-1-30_bi-name-0"]) == 30
    assert data["s-t-1-30_bi-name-1"] == "ShortName"
