import unittest
from importlib.util import find_spec
from pathlib import Path


@unittest.skipUnless(find_spec("streamlit") and find_spec("altair"), "Optional dashboard")
class Dashboard(unittest.TestCase):
    def test_review_controls(self):
        from streamlit.testing.v1 import AppTest

        path = Path(__file__).resolve().parents[1] / "dashboard.py"
        app = AppTest.from_file(str(path), default_timeout=60).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value, "720")
        app.sidebar.checkbox[0].check().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value, "620")
        self.assertEqual(len(app.dataframe[1].value), 3)
        app.sidebar.slider[1].set_range(1, 25)
        app.main.checkbox[0].uncheck().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.dataframe[0].value), 25)
        driver = app.multiselect[0].options[0]
        app.multiselect[0].select(driver).run()
        self.assertFalse(app.exception)
        self.assertTrue(app.dataframe[0].value.driver.eq(driver).all())
