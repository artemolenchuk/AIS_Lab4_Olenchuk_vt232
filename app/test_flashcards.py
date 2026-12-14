"""Contract/error tests; the 10-prompt model results are in local_models_demo.ipynb."""
from io import BytesIO
import json
import socket
import unittest
from unittest.mock import patch
import urllib.error

from flashcards import AppError, create_cards, validate_source

SOURCE = 'Столиця Франції — Париж.'
CARD = {'question':'Яка столиця Франції?', 'answer':'Париж.', 'quote':SOURCE}

class AppTests(unittest.TestCase):
    def response(self, content, finish='stop'):
        return BytesIO(json.dumps({'choices':[{'finish_reason':finish,'message':{'content':content}}],
            'usage':{'completion_tokens':40}}).encode())

    @patch('urllib.request.OpenerDirector.open')
    def test_valid_card_is_returned(self, op):
        op.return_value = self.response(json.dumps({'cards':[CARD]}))
        self.assertEqual(create_cards(SOURCE)['cards'],[CARD])

    @patch('urllib.request.OpenerDirector.open')
    def test_empty_input_never_calls_server(self, op):
        with self.assertRaisesRegex(AppError,'порожній'): create_cards('  ')
        op.assert_not_called()

    def test_oversized_utf8_is_rejected(self):
        with self.assertRaisesRegex(AppError,'завеликий'): validate_source('ї'*1301)

    @patch('urllib.request.OpenerDirector.open')
    def test_offline_error_is_actionable(self, op):
        op.side_effect=urllib.error.URLError(ConnectionRefusedError())
        with self.assertRaisesRegex(AppError,'Запустіть Ollama'): create_cards(SOURCE)

    @patch('urllib.request.OpenerDirector.open')
    def test_timeout_is_explained(self, op):
        op.side_effect=socket.timeout()
        with self.assertRaisesRegex(AppError,'очікування'): create_cards(SOURCE)

    @patch('urllib.request.OpenerDirector.open')
    def test_invalid_json_is_not_saved(self, op):
        op.return_value=self.response('Ось картки: [')
        with self.assertRaisesRegex(AppError,'JSON'): create_cards(SOURCE)

    @patch('urllib.request.OpenerDirector.open')
    def test_truncated_json_is_rejected(self, op):
        op.return_value=self.response(json.dumps({'cards':[CARD]}),'length')
        with self.assertRaisesRegex(AppError,'обрізана'): create_cards(SOURCE)

    @patch('urllib.request.OpenerDirector.open')
    def test_invented_quote_is_rejected(self, op):
        op.return_value=self.response(json.dumps({'cards':[{**CARD,'quote':'Берлін — столиця Франції.'}]}))
        with self.assertRaisesRegex(AppError,'цитату'): create_cards(SOURCE)

    @patch('urllib.request.OpenerDirector.open')
    def test_nonexistent_model_is_explained(self, op):
        op.side_effect=urllib.error.HTTPError('http://localhost',404,'not found',{},None)
        with self.assertRaisesRegex(AppError,'не знайдено'): create_cards(SOURCE)

    @patch('urllib.request.OpenerDirector.open')
    def test_remote_endpoint_is_rejected(self, op):
        with self.assertRaisesRegex(AppError,'локальний'): create_cards(SOURCE,'https://example.com/v1')
        op.assert_not_called()

if __name__ == '__main__': unittest.main(verbosity=2)
