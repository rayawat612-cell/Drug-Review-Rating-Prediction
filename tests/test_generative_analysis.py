import unittest
from src.generative_analysis import prompts, clean_summary, clean_sentiment

class Tests(unittest.TestCase):
    def test_prompts(self):
        row = {'drugName':'Example','condition':'Unknown','review':'Synthetic review'}
        direct = prompts(row,'direct')
        structured = prompts(row,'structured')
        self.assertNotIn('Drug:',direct[0])
        self.assertIn('Drug: Example',structured[0])
        self.assertIn('positive or negative',structured[1])
    def test_summary_limit(self):
        self.assertEqual(len(clean_summary(' '.join(['word']*15)).split()),10)
    def test_sentiment(self):
        self.assertEqual(clean_sentiment('Positive.'),'positive')
        self.assertEqual(clean_sentiment('negative'),'negative')
        self.assertEqual(clean_sentiment('positive or negative'),'unparsed')
        self.assertEqual(clean_sentiment('unclear'),'unparsed')

if __name__ == '__main__':
    unittest.main()
