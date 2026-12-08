import hashlib
import os
import re
import sys

import pytest
from Crypto.PublicKey import RSA

_HERE = os.path.dirname(os.path.abspath(__file__))
for _path in (os.getcwd(), _HERE, os.path.dirname(_HERE)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import verifone.verifone as vf_module  # noqa: E402
from verifone.verifone import Verifone  # noqa: E402


class FakeResponse(object):
    def __init__(self, status_code=200, content=b''):
        self.status_code = status_code
        self.content = content


@pytest.fixture(scope='module')
def rsa_key():
    return RSA.generate(1024)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Make sure no test ever reaches the real Verifone servers."""
    def forbidden(*args, **kwargs):
        raise AssertionError('network access attempted')
    monkeypatch.setattr(vf_module.requests, 'post', forbidden)


@pytest.fixture
def make_client(rsa_key):
    def _make(**kwargs):
        params = dict(
            agreement_code='AGREEMENT1',
            RSA_private_key=rsa_key.export_key(),
            RSA_verifone_public_key=rsa_key.publickey().export_key(),
            software_name='TestShop',
            version='1.0',
        )
        params.update(kwargs)
        return Verifone(**params)
    return _make


@pytest.fixture
def client(make_client):
    return make_client()


def _patch_post(monkeypatch, response):
    """Ping calls have no kwargs; real requests pass headers/data."""
    def fake_post(url, *args, **kwargs):
        if 'headers' not in kwargs:
            return FakeResponse(200, b'')
        return response
    monkeypatch.setattr(vf_module.requests, 'post', fake_post)


def test_init_defaults_currency_to_eur(client):
    assert client._currency == 'EUR'
    assert client._interface_version == '5'
    assert client.test_mode == 0


def test_init_invalid_currency_falls_back_to_default(make_client):
    assert make_client(currency='E1')._currency == 'EUR'


def test_init_lowercase_currency_is_uppercased(make_client):
    assert make_client(currency='usd')._currency == 'USD'


def test_currency_property_returns_iso_numeric_code(client):
    assert client.currency == '978'  # EUR
    client.currency = 'usd'
    assert client.currency == '840'  # USD


def test_endpoints_test_mode_and_production(make_client):
    test_client = make_client(test_mode=1)
    assert test_client.endpoint == 'https://epayment.test.point.fi/pw/serverinterface'
    assert test_client.endpoint2 == 'https://epayment.test.point.fi/pw/serverinterface'

    prod_client = make_client(test_mode=0)
    assert prod_client.endpoint == 'https://epayment1.point.fi/pw/serverinterface'
    assert prod_client.endpoint2 == 'https://epayment2.point.fi/pw/serverinterface'


def test_posturl_in_test_mode_does_not_touch_network(make_client):
    client = make_client(test_mode=1)
    assert client.posturl == 'https://epayment.test.point.fi/pw/payment'


def test_posturl_falls_back_to_second_node(client, monkeypatch):
    responses = iter([FakeResponse(500), FakeResponse(200)])
    calls = []

    def fake_post(url, *args, **kwargs):
        calls.append(url)
        return next(responses)

    monkeypatch.setattr(vf_module.requests, 'post', fake_post)
    assert client.posturl == 'https://epayment2.point.fi/pw/payment'
    assert calls == [
        'https://epayment1.point.fi/pw/payment',
        'https://epayment2.point.fi/pw/payment',
    ]


def test_test_mode_setter_validates_values(client):
    client.test_mode = 1
    assert client.test_mode == 1

    client.test_mode = None
    assert client.test_mode == 0

    with pytest.raises(ValueError):
        client.test_mode = 2


@pytest.mark.parametrize('bad_value', ['', 'EURO', 'E1Z'])
def test_currency_setter_rejects_bad_values(client, bad_value):
    with pytest.raises(ValueError):
        client.currency = bad_value


def test_currency_setter_uppercases_value(client):
    client.currency = 'sek'
    assert client._currency == 'SEK'


def test_generate_token_matches_sha256_reference(client):
    order_no = 'ORDER-1'
    timestamp = '2018-08-03 06:59:52'
    expected = hashlib.sha256(
        'AGREEMENT1;ORDER-1;2018-08-03 06:59:52'.encode('utf-8')
    ).hexdigest()[:32].upper()
    assert client.generate_token(order_no, timestamp) == expected


def test_get_substring_and_format_to_integer(client):
    assert client.get_substring('abcdef', 3) == 'abc'
    assert client.get_substring('ab', 3) == 'ab'
    assert client.get_substring(12345, 3) == '123'
    assert client.format_to_integer(12.5) == 1250
    assert client.format_to_integer(1.23) == 123


def test_get_plaintext_is_sorted_and_terminated(client):
    assert client.get_plaintext({'b': 1, 'a': 'x'}) == b'a=x;b=1;'


def test_parse_response_decodes_values(client):
    result = client.parse_response(b'a=1&b=2018-08-03+06%3A59%3A52')
    assert result == {'a': '1', 'b': '2018-08-03 06:59:52'}


def test_build_product_data_indexes_and_optional_fields(client):
    items = [
        {'name': 'A' * 40, 'pieces': 2, 'vat': 24, 'amount_gross': 12.5, 'discount': 10},
        {'name': 'B', 'pieces': 1, 'vat': 0, 'unit_cost': 3.0},
    ]
    result = client.build_product_data(items)

    assert result['s-t-1-30_bi-name-0'] == 'A' * 30
    assert result['i-t-1-11_bi-unit-count-0'] == 2
    assert result['i-t-1-4_bi-vat-percentage-0'] == 2400
    assert result['i-t-1-4_bi-discount-percentage-0'] == 1000
    assert result['l-t-1-20_bi-gross-amount-0'] == 1250

    assert result['s-t-1-30_bi-name-1'] == 'B'
    assert result['i-t-1-4_bi-discount-percentage-1'] == 0
    assert result['l-t-1-20_bi-unit-cost-1'] == 300
    assert 'l-t-1-20_bi-gross-amount-1' not in result


def test_check_product_names_truncates_in_place(client):
    data = {'s-t-1-30_bi-name-0': 'X' * 35, 'other-key': 'Y' * 35}
    client.check_product_names(data)
    assert data['s-t-1-30_bi-name-0'] == 'X' * 30
    assert data['other-key'] == 'Y' * 35


def test_generate_signature_verifies_and_rejects_unknown_type(client):
    data = {'a': '1', 'b': 'two'}
    plaintext = client.get_plaintext(data)

    sig1 = client.generate_signature(data, 'SHA1')
    assert len(sig1) == 256  # 128 bytes as upper-case hex
    assert client.verify_signature(sig1, 'SHA1', plaintext)

    sig2 = client.generate_signature(data, 'SHA512')
    assert client.verify_signature(sig2, 'SHA512', plaintext)

    with pytest.raises(ValueError):
        client.generate_signature(data, 'MD5')


def test_verify_response_accepts_valid_signatures(client):
    payload = {
        'l-f-1-20_request-id': '1',
        's-f-1-30_operation': 'remove-saved-payment-method',
        'l-t-1-10_removed-count': '1',
    }
    signed = dict(payload)
    signed['s-t-256-256_signature-one'] = client.generate_signature(payload, 'SHA1')
    signed['s-t-256-256_signature-two'] = client.generate_signature(payload, 'SHA512')

    assert client.verify_response(signed) is True
    # verify_response must not mutate the caller's dictionary
    assert 's-t-256-256_signature-one' in signed


def test_verify_response_rejects_bad_signature(client):
    response = {
        'l-f-1-20_request-id': '1',
        's-t-256-256_signature-one': '00' * 128,
        's-t-256-256_signature-two': '00' * 128,
    }
    with pytest.raises(ValueError, match='SignatureVerificationFailed'):
        client.verify_response(response)


def test_send_request_raises_on_verifone_error_message(client, monkeypatch):
    _patch_post(monkeypatch, FakeResponse(200, b's-f-1-30_error-message=Invalid+operation'))
    with pytest.raises(ValueError, match='Invalid operation'):
        client.is_available()


def test_send_request_returns_error_dict_when_configured(make_client, monkeypatch):
    client = make_client(return_error_dict=1)
    _patch_post(monkeypatch, FakeResponse(200, b's-f-1-30_error-message=Invalid+operation'))
    result = client.is_available()
    assert result == {'s-f-1-30_error-message': 'Invalid operation'}


def test_list_payment_methods_sends_currency_code(client, monkeypatch):
    captured = {}

    def fake_send(options):
        captured.update(options)
        return 'ok'

    monkeypatch.setattr(client, 'send_request', fake_send)
    assert client.list_payment_methods() == 'ok'
    assert captured['s-f-1-30_operation'] == 'list-payment-methods'
    assert captured['i-f-1-3_currency-code'] == '978'


def test_process_payment_fills_timestamps_and_converts_country(client, monkeypatch):
    captured = {}

    def fake_send(options):
        captured.update(options)
        return 'ok'

    monkeypatch.setattr(client, 'send_request', fake_send)
    data = {
        's-f-1-36_order-number': 'ORDER-1',
        'i-t-1-3_delivery-address-country-code': 'FI',
    }
    client.process_payment(data)

    timestamp = data['t-f-14-19_payment-timestamp']
    assert re.match(r'^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$', timestamp)
    assert data['t-f-14-19_order-timestamp'] == timestamp
    assert data['i-t-1-3_delivery-address-country-code'] == '246'  # Finland
    assert captured['i-f-1-3_order-currency-code'] == '978'
