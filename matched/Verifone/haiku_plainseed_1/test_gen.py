# -*- coding: utf-8 -*-
"""Unit tests for verifone.verifone.Verifone.

No network access is performed: every HTTP call made through ``requests.post``
is replaced with a fake that returns canned responses.
"""
import re

import pytest
import requests
from Crypto.PublicKey import RSA

from verifone.verifone import Verifone


TEST_URL = 'https://epayment.test.point.fi/pw/serverinterface'
PROD_URL_1 = 'https://epayment1.point.fi/pw/serverinterface'
PROD_URL_2 = 'https://epayment2.point.fi/pw/serverinterface'


class FakeResponse(object):
    """Minimal stand-in for requests.Response."""

    def __init__(self, status_code=200, content=b''):
        self.status_code = status_code
        self.content = content


@pytest.fixture(scope='module')
def keys():
    """Generate two RSA key pairs once for the whole module (client and Verifone)."""
    client_key = RSA.generate(1024)
    verifone_key = RSA.generate(1024)
    return {
        'client_private': client_key.export_key().decode('ascii'),
        'client_public': client_key.publickey().export_key().decode('ascii'),
        'verifone_private': verifone_key.export_key().decode('ascii'),
        'verifone_public': verifone_key.publickey().export_key().decode('ascii'),
    }


def make_client(keys, **kwargs):
    defaults = dict(
        agreement_code='AGR123',
        RSA_private_key=keys['client_private'],
        RSA_verifone_public_key=keys['verifone_public'],
        software_name='TestShop',
        version='1.0',
    )
    defaults.update(kwargs)
    return Verifone(**defaults)


def signed_body(keys, fields):
    """Build a urlencoded response body signed with Verifone's private key."""
    signer = make_client(
        keys,
        RSA_private_key=keys['verifone_private'],
        RSA_verifone_public_key=keys['client_public'],
    )
    fields = dict(fields)
    fields['s-t-256-256_signature-one'] = signer.generate_signature(fields, 'SHA1').decode('ascii')
    fields['s-t-256-256_signature-two'] = signer.generate_signature(fields, 'SHA512').decode('ascii')
    return '&'.join('{}={}'.format(k, v) for k, v in fields.items()).encode('ascii')


def install_post(monkeypatch, *responses):
    """Replace requests.post with a fake that returns the given responses in order.

    The last response is repeated once the queue is exhausted. Returns the list
    of recorded calls (each a dict with 'url' and 'data' keys).
    """
    queue = list(responses)
    calls = []

    def fake_post(url, headers=None, data=None, **kwargs):
        calls.append({'url': url, 'data': data})
        if len(queue) > 1:
            return queue.pop(0)
        return queue[0]

    monkeypatch.setattr(requests, 'post', fake_post)
    return calls


def test_default_currency_is_eur(keys):
    client = make_client(keys)
    assert client.currency == '978'  # numeric ISO 4217 code for EUR


def test_currency_setter_normalizes_to_uppercase(keys):
    client = make_client(keys)
    client.currency = 'usd'
    assert client._currency == 'USD'
    assert client.currency == '840'  # numeric ISO 4217 code for USD


def test_currency_setter_rejects_invalid_values(keys):
    client = make_client(keys)
    with pytest.raises(ValueError, match='can not be empty'):
        client.currency = ''
    with pytest.raises(ValueError, match='length'):
        client.currency = 'EURO'
    with pytest.raises(ValueError, match='Only letters'):
        client.currency = 'E1R'


def test_check_currency_falls_back_to_default_for_invalid_input(keys):
    client = make_client(keys)
    assert client.check_currency('') == 'EUR'
    assert client.check_currency('EURO') == 'EUR'
    assert client.check_currency('12A') == 'EUR'
    assert client.check_currency('usd') == 'USD'


def test_test_mode_setter_accepts_zero_one_and_falsy(keys):
    client = make_client(keys)
    client.test_mode = 1
    assert client.test_mode == 1
    client.test_mode = 0
    assert client.test_mode == 0
    client.test_mode = None
    assert client.test_mode == 0


def test_test_mode_setter_rejects_other_values(keys):
    client = make_client(keys)
    with pytest.raises(ValueError, match='Test mode can be 1 or 0'):
        client.test_mode = 2


def test_endpoints_for_production_and_test_modes(keys):
    prod = make_client(keys, test_mode=0)
    assert prod.endpoint == PROD_URL_1
    assert prod.endpoint2 == PROD_URL_2
    assert prod.posturl1 == 'https://epayment1.point.fi/pw/payment'
    assert prod.posturl2 == 'https://epayment2.point.fi/pw/payment'

    test = make_client(keys, test_mode=1)
    assert test.endpoint == TEST_URL
    assert test.endpoint2 == TEST_URL
    assert test.posturl1 == 'https://epayment.test.point.fi/pw/payment'
    assert test.posturl2 == 'https://epayment.test.point.fi/pw/payment'


def test_posturl_in_test_mode_does_not_ping_server(keys, monkeypatch):
    def forbidden_post(*args, **kwargs):
        raise AssertionError('no network call expected in test mode')

    monkeypatch.setattr(requests, 'post', forbidden_post)
    client = make_client(keys, test_mode=1)
    assert client.posturl == 'https://epayment.test.point.fi/pw/payment'


def test_get_endpoint_url_falls_back_to_second_node(keys, monkeypatch):
    calls = install_post(monkeypatch, FakeResponse(500), FakeResponse(200))
    client = make_client(keys, test_mode=0)

    assert client.get_endpoint_url() == PROD_URL_2
    assert [c['url'] for c in calls] == [PROD_URL_1, PROD_URL_2]


def test_format_to_integer_converts_to_cents(keys):
    client = make_client(keys)
    assert client.format_to_integer(1.23) == 123
    assert client.format_to_integer(19.99) == 1999
    assert client.format_to_integer(100) == 10000


def test_get_substring_truncates_and_converts_to_string(keys):
    client = make_client(keys)
    assert client.get_substring('abcdef', 3) == 'abc'
    assert client.get_substring('ab', 5) == 'ab'
    assert client.get_substring(12345, 3) == '123'


def test_get_plaintext_sorts_keys_and_terminates_with_semicolon(keys):
    client = make_client(keys)
    plaintext = client.get_plaintext({'b': 1, 'a': 'x'})
    assert plaintext == b'a=x;b=1;'


def test_parse_response_decodes_and_unquotes_values(keys):
    client = make_client(keys)
    content = (b's-f-1-30_operation=process-payment'
               b'&t-f-14-19_request-timestamp=2018-08-03+06%3A59%3A52'
               b'&l-f-1-20_request-id=42')
    result = client.parse_response(content)
    assert result == {
        's-f-1-30_operation': 'process-payment',
        't-f-14-19_request-timestamp': '2018-08-03 06:59:52',
        'l-f-1-20_request-id': '42',
    }


def test_build_product_data_formats_items_and_defaults(keys):
    client = make_client(keys)
    items = [
        {'name': 'A' * 40, 'pieces': 2, 'vat': 24, 'amount_gross': 12.5},
        {'name': 'B', 'pieces': 1, 'vat': 0, 'discount': 10, 'unit_cost': 3.33},
    ]
    product = client.build_product_data(items)

    assert product['s-t-1-30_bi-name-0'] == 'A' * 30
    assert product['i-t-1-11_bi-unit-count-0'] == 2
    assert product['i-t-1-4_bi-vat-percentage-0'] == 2400
    assert product['i-t-1-4_bi-discount-percentage-0'] == 0
    assert product['l-t-1-20_bi-gross-amount-0'] == 1250
    assert 'l-t-1-20_bi-net-amount-0' not in product
    assert product['i-t-1-4_bi-discount-percentage-1'] == 1000
    assert product['l-t-1-20_bi-unit-cost-1'] == 333


def test_signature_round_trip_for_sha1_and_sha512(keys):
    client = make_client(
        keys,
        RSA_private_key=keys['client_private'],
        RSA_verifone_public_key=keys['client_public'],
    )
    data = {'a': '1', 'b': 'two'}

    for sig_type in ('SHA1', 'SHA512'):
        signature = client.generate_signature(data, sig_type)
        assert signature == signature.upper()
        assert len(signature) == 256  # 1024-bit key -> 128 bytes -> 256 hex chars
        assert client.verify_signature(signature.decode('ascii'), sig_type,
                                       client.get_plaintext(data)) is True
        tampered = client.get_plaintext({'a': '1', 'b': 'changed'})
        assert client.verify_signature(signature.decode('ascii'), sig_type, tampered) is False


def test_generate_signature_rejects_unknown_type(keys):
    client = make_client(keys)
    with pytest.raises(ValueError, match='WrongSignatureType'):
        client.generate_signature({'a': '1'}, 'MD5')


def test_verify_response_accepts_valid_signatures(keys):
    client = make_client(
        keys,
        RSA_private_key=keys['client_private'],
        RSA_verifone_public_key=keys['verifone_public'],
    )
    body = signed_body(keys, {
        's-f-1-30_operation': 'is-available',
        'i-f-1-1_availability': '2',
    })
    parsed = client.parse_response(body)
    assert client.verify_response(parsed) is True


def test_verify_response_rejects_tampered_data(keys):
    client = make_client(
        keys,
        RSA_private_key=keys['client_private'],
        RSA_verifone_public_key=keys['verifone_public'],
    )
    body = signed_body(keys, {
        's-f-1-30_operation': 'is-available',
        'i-f-1-1_availability': '2',
    })
    parsed = client.parse_response(body)
    parsed['i-f-1-1_availability'] = '0'

    with pytest.raises(ValueError, match='SignatureVerificationFailed'):
        client.verify_response(parsed)


def test_send_request_returns_verified_response(keys, monkeypatch):
    body = signed_body(keys, {
        's-f-1-30_operation': 'is-available',
        'i-f-1-1_availability': '2',
    })
    calls = install_post(monkeypatch, FakeResponse(200, body))
    client = make_client(
        keys,
        test_mode=1,
        RSA_verifone_public_key=keys['verifone_public'],
    )

    result = client.is_available()

    assert result['i-f-1-1_availability'] == '2'
    assert 's-t-256-256_signature-one' in result
    request_calls = [c for c in calls if c['data'] is not None]
    assert len(request_calls) == 1
    assert request_calls[0]['url'] == TEST_URL
    assert request_calls[0]['data']['s-f-1-30_operation'] == 'is-available'
    assert request_calls[0]['data']['s-f-1-36_merchant-agreement-code'] == 'AGR123'


def test_send_request_raises_connection_error_on_http_error(keys, monkeypatch):
    install_post(monkeypatch, FakeResponse(500, b'boom'))
    client = make_client(keys, test_mode=1)

    with pytest.raises(ConnectionError):
        client.is_available()


def test_send_request_returns_error_dict_when_configured(keys, monkeypatch):
    body = b's-f-1-30_error-message=Not+allowed'
    install_post(monkeypatch, FakeResponse(200, body))
    client = make_client(keys, test_mode=1, return_error_dict=1)

    result = client.is_available()

    assert result == {'s-f-1-30_error-message': 'Not allowed'}


def test_send_request_raises_value_error_on_error_message(keys, monkeypatch):
    body = b's-f-1-30_error-message=Not+allowed'
    install_post(monkeypatch, FakeResponse(200, body))
    client = make_client(keys, test_mode=1, return_error_dict=0)

    with pytest.raises(ValueError, match='Not allowed'):
        client.is_available()


def test_process_payment_converts_country_and_sets_timestamps(keys):
    client = make_client(keys)
    captured = {}

    def fake_send_request(options):
        captured.update(options)
        return 'ok'

    client.send_request = fake_send_request
    data = {
        's-f-1-36_order-number': '1001',
        'l-f-1-20_order-gross-amount': 1000,
        's-f-1-30_buyer-first-name': 'Jane',
        's-f-1-30_buyer-last-name': 'Doe',
        's-f-1-100_buyer-email-address': 'jane@example.com',
        'i-t-1-3_delivery-address-country-code': 'FI',
        's-f-1-30_payment-method-code': 'CARD',
    }

    assert client.process_payment(data) == 'ok'
    assert captured['s-f-1-30_operation'] == 'process-payment'
    assert captured['i-f-1-3_order-currency-code'] == '978'
    assert captured['i-t-1-3_delivery-address-country-code'] == '246'  # Finland
    timestamp_pattern = re.compile(r'^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$')
    assert timestamp_pattern.match(captured['t-f-14-19_payment-timestamp'])
    assert timestamp_pattern.match(captured['t-f-14-19_order-timestamp'])


def test_check_product_names_truncates_only_product_name_fields(keys):
    client = make_client(keys)
    data = {
        's-t-1-30_bi-name-0': 'x' * 31,
        'other-field': 'y' * 40,
    }

    client.check_product_names(data)

    assert data['s-t-1-30_bi-name-0'] == 'x' * 30
    assert data['other-field'] == 'y' * 40


def test_generate_payment_data_builds_values_and_signatures(keys):
    client = make_client(keys)
    data = {
        'order_number': '1001',
        'locale': 'fi_FI',
        'amount_gross': 19.99,
        'first_name': 'Jane',
        'last_name': 'Doe',
        'email': 'jane@example.com',
        'country': 'FI',
        'cancel_url': 'https://shop/cancel',
        'error_url': 'https://shop/error',
        'expired_url': 'https://shop/expired',
        'rejected_url': 'https://shop/rejected',
        'success_url': 'https://shop/success',
        'success_url_server': 'https://shop/success-server',
        'products': [{'name': 'Item', 'pieces': 1, 'vat': 24, 'amount_gross': 19.99}],
        'payment_timestamp': '2018-08-03 06:59:52',
        'order_timestamp': '2018-08-03 06:59:52',
    }

    values = client.generate_payment_data(data)

    assert values['i-t-1-3_delivery-address-country-code'] == '246'
    assert values['l-f-1-20_order-gross-amount'] == 1999
    assert len(values['s-f-32-32_payment-token']) == 32
    assert values['s-f-1-36_order-number'] == '1001'
    assert values['i-f-1-3_order-currency-code'] == '978'
    assert len(values['s-t-256-256_signature-one']) == 256
    assert len(values['s-t-256-256_signature-two']) == 256
