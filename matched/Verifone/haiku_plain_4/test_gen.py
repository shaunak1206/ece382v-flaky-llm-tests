import hashlib
from urllib.parse import urlencode

import pytest
from Crypto.PublicKey import RSA

import verifone.verifone as vmod
from verifone.verifone import Verifone


FAKE_URL = 'https://fake.example/pw/serverinterface'


class FakeResponse:
    def __init__(self, status_code=200, content=b''):
        self.status_code = status_code
        self.content = content


@pytest.fixture(scope="module")
def keys():
    merchant = RSA.generate(1024)
    verifone_key = RSA.generate(1024)
    return {
        'merchant_private': merchant.export_key(),
        'merchant_public': merchant.publickey().export_key(),
        'verifone_private': verifone_key.export_key(),
        'verifone_public': verifone_key.publickey().export_key(),
    }


@pytest.fixture
def make_client(keys):
    def _make(**kwargs):
        params = dict(
            agreement_code='AGR123',
            RSA_private_key=keys['merchant_private'],
            RSA_verifone_public_key=keys['verifone_public'],
            software_name='TestShop',
            version='1.0',
        )
        params.update(kwargs)
        return Verifone(**params)
    return _make


def capture_sent(client, monkeypatch):
    sent = []

    def fake_send_request(options):
        sent.append(dict(options))
        return {'result': 'ok'}

    monkeypatch.setattr(client, 'send_request', fake_send_request)
    return sent


def sign_response(keys, fields):
    """Build a response body signed the way Verifone would sign it."""
    verifone_side = Verifone('AGR123', keys['verifone_private'], keys['merchant_public'], 'VF', '1')
    full = dict(fields)
    full['s-t-256-256_signature-one'] = verifone_side.generate_signature(fields, 'SHA1').decode()
    full['s-t-256-256_signature-two'] = verifone_side.generate_signature(fields, 'SHA512').decode()
    return urlencode(full).encode()


def test_init_defaults(make_client):
    client = make_client()
    assert client._currency == 'EUR'
    assert client._interface_version == '5'
    assert client.test_mode == 0
    assert client._return_error_dict == 0
    assert client._software_name == 'TestShop'


@pytest.mark.parametrize('currency_in, expected', [
    ('usd', 'USD'),
    ('EU1', 'EUR'),
    ('', 'EUR'),
    ('EURO', 'EUR'),
])
def test_init_normalizes_or_defaults_currency(make_client, currency_in, expected):
    client = make_client(currency=currency_in)
    assert client._currency == expected


def test_production_endpoints(make_client):
    client = make_client()
    assert client.endpoint == 'https://epayment1.point.fi/pw/serverinterface'
    assert client.endpoint2 == 'https://epayment2.point.fi/pw/serverinterface'
    assert client.posturl1 == 'https://epayment1.point.fi/pw/payment'
    assert client.posturl2 == 'https://epayment2.point.fi/pw/payment'


def test_test_mode_endpoints_do_not_ping(make_client, monkeypatch):
    def fail_post(*args, **kwargs):
        raise AssertionError("no network call expected in test mode")

    monkeypatch.setattr(vmod.requests, 'post', fail_post)
    client = make_client(test_mode=1)
    assert client.endpoint == 'https://epayment.test.point.fi/pw/serverinterface'
    assert client.endpoint2 == 'https://epayment.test.point.fi/pw/serverinterface'
    assert client.posturl == 'https://epayment.test.point.fi/pw/payment'


def test_posturl_falls_back_to_node2_and_keeps_node1_when_healthy(make_client, monkeypatch):
    requested = []

    def failing_node1(url, *args, **kwargs):
        requested.append(url)
        return FakeResponse(503 if 'epayment1' in url else 200)

    monkeypatch.setattr(vmod.requests, 'post', failing_node1)
    client = make_client()
    assert client.posturl == 'https://epayment2.point.fi/pw/payment'
    assert requested == [
        'https://epayment1.point.fi/pw/payment',
        'https://epayment2.point.fi/pw/payment',
    ]

    requested.clear()
    monkeypatch.setattr(vmod.requests, 'post', lambda url, *a, **kw: (requested.append(url), FakeResponse(200))[1])
    assert client.posturl == 'https://epayment1.point.fi/pw/payment'
    assert requested == ['https://epayment1.point.fi/pw/payment']


def test_test_mode_setter_accepts_only_0_or_1(make_client):
    client = make_client()
    client.test_mode = 1
    assert client.test_mode == 1
    assert client.endpoint == 'https://epayment.test.point.fi/pw/serverinterface'

    client.test_mode = None
    assert client.test_mode == 0

    with pytest.raises(ValueError):
        client.test_mode = 2


def test_currency_property_returns_numeric_code(make_client):
    assert make_client().currency == '978'
    assert make_client(currency='USD').currency == '840'


def test_currency_setter_normalizes_case(make_client):
    client = make_client()
    client.currency = 'usd'
    assert client._currency == 'USD'
    assert client.currency == '840'


@pytest.mark.parametrize('bad_value', ['', 'EU', 'EURO', 'E1R'])
def test_currency_setter_rejects_malformed_values(make_client, bad_value):
    client = make_client()
    with pytest.raises(ValueError):
        client.currency = bad_value


def test_format_to_integer(make_client):
    client = make_client()
    assert client.format_to_integer(1.23) == 123
    assert client.format_to_integer(100) == 10000
    assert client.format_to_integer(12.5) == 1250


def test_get_substring_truncates_and_stringifies(make_client):
    client = make_client()
    assert client.get_substring('abcdef', 3) == 'abc'
    assert client.get_substring('short', 30) == 'short'
    assert client.get_substring(12345, 3) == '123'


def test_get_plaintext_is_sorted_and_terminated(make_client):
    client = make_client()
    assert client.get_plaintext({'b': 1, 'a': 'x y'}) == b'a=x y;b=1;'


def test_generate_token_matches_sha256_prefix(make_client):
    client = make_client()
    token = client.generate_token('ORDER1', '2020-01-01 00:00:00')
    expected = hashlib.sha256(b'AGR123;ORDER1;2020-01-01 00:00:00').hexdigest()[:32].upper()
    assert token == expected
    assert len(token) == 32


def test_generate_and_verify_signature_round_trip(make_client, keys):
    # Client whose "Verifone" public key is the merchant's own key, so it can verify its own signatures.
    signer = make_client(RSA_verifone_public_key=keys['merchant_public'])
    data = {'a': '1', 'b': 'two'}
    sig_sha1 = signer.generate_signature(data, 'SHA1')
    sig_sha512 = signer.generate_signature(data, 'SHA512')

    assert len(sig_sha1) == 256  # 128-byte signature as upper-case hex
    assert len(sig_sha512) == 256
    plaintext = signer.get_plaintext(data)
    assert signer.verify_signature(sig_sha1, 'SHA1', plaintext) is True
    assert signer.verify_signature(sig_sha512, 'SHA512', plaintext) is True


def test_generate_signature_rejects_unknown_type(make_client):
    client = make_client()
    with pytest.raises(ValueError, match='WrongSignatureType'):
        client.generate_signature({'a': '1'}, 'MD5')


def test_verify_signature_detects_tampered_plaintext(make_client, keys):
    signer = make_client(RSA_verifone_public_key=keys['merchant_public'])
    data = {'a': '1', 'b': 'two'}
    sig = signer.generate_signature(data, 'SHA1')
    tampered = signer.get_plaintext({'a': '1', 'b': 'changed'})
    assert signer.verify_signature(sig, 'SHA1', tampered) is False


def test_parse_response_unquotes_values(make_client):
    client = make_client()
    content = b'a=1&b=2018-08-03+06%3A59%3A52&c=%C3%A4'
    result = client.parse_response(content)
    assert result == {'a': '1', 'b': '2018-08-03 06:59:52', 'c': '\u00e4'}


def test_send_request_raises_connection_error_on_http_error(make_client, monkeypatch):
    client = make_client()
    monkeypatch.setattr(client, 'get_endpoint_url', lambda: FAKE_URL)
    monkeypatch.setattr(vmod.requests, 'post', lambda url, **kwargs: FakeResponse(500, b'boom'))
    with pytest.raises(ConnectionError):
        client.is_available()


@pytest.mark.parametrize('return_error_dict', [0, 1])
def test_send_request_handles_error_message_per_config(make_client, monkeypatch, return_error_dict):
    client = make_client(return_error_dict=return_error_dict)
    body = b's-f-1-30_error-message=Bad+request'
    monkeypatch.setattr(client, 'get_endpoint_url', lambda: FAKE_URL)
    monkeypatch.setattr(vmod.requests, 'post', lambda url, **kwargs: FakeResponse(200, body))

    if return_error_dict:
        result = client.is_available()
        assert result['s-f-1-30_error-message'] == 'Bad request'
    else:
        with pytest.raises(ValueError, match='Bad request'):
            client.is_available()


def test_send_request_returns_verified_response(make_client, keys, monkeypatch):
    client = make_client()
    fields = {'s-f-1-30_operation': 'is-available', 'i-f-1-1_availability': '2'}
    body = sign_response(keys, fields)
    monkeypatch.setattr(client, 'get_endpoint_url', lambda: FAKE_URL)
    monkeypatch.setattr(vmod.requests, 'post', lambda url, **kwargs: FakeResponse(200, body))

    result = client.is_available()
    assert result['i-f-1-1_availability'] == '2'
    assert 's-t-256-256_signature-one' in result
    assert 's-t-256-256_signature-two' in result


def test_send_request_rejects_tampered_response(make_client, keys, monkeypatch):
    client = make_client()
    fields = {'s-f-1-30_operation': 'is-available', 'i-f-1-1_availability': '2'}
    body = sign_response(keys, fields).replace(b'i-f-1-1_availability=2', b'i-f-1-1_availability=1')
    monkeypatch.setattr(client, 'get_endpoint_url', lambda: FAKE_URL)
    monkeypatch.setattr(vmod.requests, 'post', lambda url, **kwargs: FakeResponse(200, body))

    with pytest.raises(ValueError, match='SignatureVerificationFailed'):
        client.is_available()


def test_build_product_data_formats_amounts_and_defaults(make_client):
    client = make_client()
    products = [
        {'name': 'Shirt', 'pieces': 2, 'vat': 24, 'discount': 10,
         'amount_gross': 12.5, 'unit_cost': 5.0},
        {'name': 'X' * 40, 'pieces': 1, 'vat': 0},
    ]
    result = client.build_product_data(products)

    assert result['s-t-1-30_bi-name-0'] == 'Shirt'
    assert result['i-t-1-11_bi-unit-count-0'] == 2
    assert result['i-t-1-4_bi-vat-percentage-0'] == 2400
    assert result['i-t-1-4_bi-discount-percentage-0'] == 1000
    assert result['l-t-1-20_bi-gross-amount-0'] == 1250
    assert result['l-t-1-20_bi-unit-cost-0'] == 500

    assert result['s-t-1-30_bi-name-1'] == 'X' * 30
    assert result['i-t-1-4_bi-discount-percentage-1'] == 0


def test_process_payment_normalizes_country_and_adds_timestamps(make_client, monkeypatch):
    client = make_client()
    sent = capture_sent(client, monkeypatch)
    data = {
        's-f-1-36_order-number': 'O1',
        'i-t-1-3_delivery-address-country-code': 'FI',
        'l-f-1-20_order-gross-amount': 100,
    }

    client.process_payment(data)

    options = sent[0]
    assert options['s-f-1-30_operation'] == 'process-payment'
    assert options['i-f-1-3_order-currency-code'] == '978'
    assert options['i-t-1-3_delivery-address-country-code'] == '246'  # Finland numeric code
    assert 't-f-14-19_payment-timestamp' in options
    assert 't-f-14-19_order-timestamp' in options
