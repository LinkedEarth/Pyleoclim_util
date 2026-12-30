"""Tests for pyleoclim.core.ui.PSD

Naming rules:
1. class: Test{filename}{Class}{method} with appropriate camel case
2. function: test_{method}_t{test_id}

Notes on how to test:
0. Make sure [pytest](https://docs.pytest.org) has been installed: `pip install pytest`
1. execute `pytest {directory_path}` in terminal to perform all tests in all testing files inside the specified directory
2. execute `pytest {file_path}` in terminal to perform all tests in the specified file
3. execute `pytest {file_path}::{TestClass}::{test_method}` in terminal to perform a specific test class/method inside the specified file
4. after `pip install pytest-xdist`, one may execute "pytest -n 4" to test in parallel with number of workers specified by `-n`
5. for more details, see https://docs.pytest.org/en/stable/usage.html
"""

import pytest


import pyleoclim as pyleo

# Tests below
class TestUiPsdPlot:
    """Tests for PSD.plot()"""

    def test_plot_t0(self, gen_ts):
        """Test PSD.plot() with default parameters"""
        ts = gen_ts()
        psd = ts.spectral(method="mtm")
        fig, ax = psd.plot()
        pyleo.closefig(fig)

    def test_plot_t1_beta_in_frequency_and_legend_false(self, gen_ts):
        """Test PSD.plot() aligns beta slope when in_period=False and respects legend=False"""
        ts = gen_ts(nt=256, alpha=1.0)
        ts.label = None
        psd_beta = ts.spectral(method="mtm").beta_est()

        fig, ax = psd_beta.plot(
            in_period=False,
            plot_beta=True,
            legend=False,
            beta_kwargs={"c": "tab:red", "label": "slope"},
        )
        assert len(ax.lines) == 2
        assert ax.get_legend() is None
        assert ax.lines[1].get_color() == "tab:red"
        psd_x = ax.lines[0].get_xdata()
        beta_x = ax.lines[1].get_xdata()
        assert beta_x.min() >= psd_x.min()
        assert beta_x.max() <= psd_x.max()
        pyleo.closefig(fig)

        fig_lbl, ax_lbl = psd_beta.plot(plot_beta=True, legend=True)
        lbl_text = ax_lbl.get_legend().get_texts()[0].get_text()
        assert "None" not in lbl_text
        assert r"\hat \beta" in lbl_text
        pyleo.closefig(fig_lbl)


class TestUiPsdSignifTest:
    """Tests for PSD.signif_test()"""

    @pytest.mark.parametrize("method", ["ar1sim", "uar1", "ar1asym", "CN"])
    def test_signif_test_t0(self, method, gen_ts):
        """Test PSD.signif_test() with default parameters"""
        ts = gen_ts()
        psd = ts.spectral(method="mtm")
        psd_signif = psd.signif_test(number=10, method=method)
        fig, ax = psd_signif.plot()
        pyleo.closefig(fig)

    # Test specifically for Lomb-Scargle method

    def test_signif_t1(self, gen_ts):
        """Test with Lomb-Scargle to make sure parallel processing is working or bypassed correctly"""
        ts = gen_ts()
        psd = ts.spectral(method="lomb_scargle")
        psd_signif = psd.signif_test(number=10)

