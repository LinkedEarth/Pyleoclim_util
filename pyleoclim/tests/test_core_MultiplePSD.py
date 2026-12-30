"""Tests for pyleoclim.core.ui.MultiplePSD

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

import numpy as np
import pytest

import pyleoclim as pyleo


# Tests below
class TestUiMultiplePsdBetaEst:
    """Tests for MultiplePSD.beta_est()"""

    def test_beta_est_t0(self, gen_ts, eps=0.3):
        """Test MultiplePSD.beta_est() of a list of colored noise"""
        alphas = np.arange(0.5, 1.5, 0.1)
        series_list = []
        for idx, alpha in enumerate(alphas):
            series_list.append(gen_ts(nt=1000, alpha=alpha))

        ts_surrs = pyleo.MultipleSeries(series_list=series_list)
        psds = ts_surrs.spectral(method="mtm")
        betas = psds.beta_est().beta_est_res["beta"]
        for idx, beta in enumerate(betas):
            assert np.abs(beta - alphas[idx]) < eps


class TestUiMultiplePsdPlot:
    """Tests for MultiplePSD.plot()"""

    @staticmethod
    def _make_beta_multiple_psd():
        t = np.arange(256)
        s1 = pyleo.Series(
            time=t,
            value=pyleo.utils.gen_ts(model="colored_noise", t=t, alpha=1.0, seed=1)[1],
            label="alpha=1.0",
            verbose=False,
        )
        s2 = pyleo.Series(
            time=t,
            value=pyleo.utils.gen_ts(model="colored_noise", t=t, alpha=1.5, seed=2)[1],
            label="alpha=1.5",
            verbose=False,
        )
        psds = pyleo.MultiplePSD([s1.spectral(method="mtm"), s2.spectral(method="mtm")])
        return psds.beta_est()

    def test_plot_t0(self, gen_ts):
        """Test MultiplePSD.plot() of a list of colored noise"""
        alphas = np.arange(0.5, 1.5, 0.1)
        series_list = []
        for idx, alpha in enumerate(alphas):
            series_list.append(gen_ts(nt=1000, alpha=alpha))

        ts_surrs = pyleo.MultipleSeries(series_list=series_list)
        psds = ts_surrs.spectral(method="mtm")
        fig, ax = psds.plot()
        pyleo.closefig(fig)

    def test_plot_t1_plot_beta_toggle(self):
        """Test MultiplePSD.plot() plot_beta=True vs plot_beta=False"""
        psds_beta = self._make_beta_multiple_psd()

        fig_on, ax_on = psds_beta.plot(plot_beta=True)
        assert len(ax_on.lines) == 4
        # Each slope line defaults to its corresponding PSD curve color
        assert ax_on.lines[1].get_color() == ax_on.lines[0].get_color()
        assert ax_on.lines[3].get_color() == ax_on.lines[2].get_color()
        assert ax_on.lines[1].get_linestyle() == "--"
        assert ax_on.lines[3].get_linestyle() == "--"
        labels_on = [t.get_text() for t in ax_on.get_legend().get_texts()]
        assert all(r"\hat \beta" in lbl for lbl in labels_on)
        pyleo.closefig(fig_on)

        fig_off, ax_off = psds_beta.plot(plot_beta=False)
        assert len(ax_off.lines) == 2
        labels_off = [t.get_text() for t in ax_off.get_legend().get_texts()]
        assert labels_off == ["alpha=1.0", "alpha=1.5"]
        pyleo.closefig(fig_off)

    def test_plot_t2_beta_kwargs_and_non_mutation(self):
        """Test MultiplePSD.plot() forwards beta_kwargs without mutating caller dict"""
        psds_beta = self._make_beta_multiple_psd()
        user_beta_kwargs = {"color": "k", "linestyle": ":", "linewidth": 2.5}
        snapshot = user_beta_kwargs.copy()

        fig, ax = psds_beta.plot(
            colors=["tab:red", "tab:blue"],
            plot_beta=True,
            beta_kwargs=user_beta_kwargs,
        )
        assert user_beta_kwargs == snapshot
        assert len(ax.lines) == 4
        assert ax.lines[0].get_color() == "tab:red"
        assert ax.lines[2].get_color() == "tab:blue"
        for slope_line in (ax.lines[1], ax.lines[3]):
            assert slope_line.get_color() == "k"
            assert slope_line.get_linestyle() == ":"
            assert slope_line.get_linewidth() == 2.5
        pyleo.closefig(fig)

        # Short-hand 'c' alias in beta_kwargs and plot_kwargs should not collide with 'color'
        fig_c, ax_c = psds_beta.plot(
            plot_kwargs={"c": "tab:green"},
            plot_beta=True,
            beta_kwargs={"c": "gray"},
        )
        assert len(ax_c.lines) == 4
        assert ax_c.lines[0].get_color() == "tab:green"
        assert ax_c.lines[1].get_color() == "gray"
        pyleo.closefig(fig_c)

    def test_plot_t3_in_period_false_and_legend_false(self):
        """Test MultiplePSD.plot() aligns beta lines in frequency space and respects legend=False"""
        psds_beta = self._make_beta_multiple_psd()

        fig, ax = psds_beta.plot(in_period=False, plot_beta=True, legend=False)
        assert len(ax.lines) == 4
        assert ax.get_legend() is None
        for idx in (0, 1):
            psd_x = ax.lines[2 * idx].get_xdata()
            beta_x = ax.lines[2 * idx + 1].get_xdata()
            assert beta_x.min() >= psd_x.min()
            assert beta_x.max() <= psd_x.max()
        pyleo.closefig(fig)

    def test_plot_t4_plot_beta_without_beta_est(self):
        """Test MultiplePSD.plot(plot_beta=True) when beta_est has not been run"""
        t = np.arange(128)
        s1 = pyleo.Series(
            time=t,
            value=pyleo.utils.gen_ts(model="colored_noise", t=t, alpha=1.0, seed=3)[1],
            label="s1",
            verbose=False,
        )
        s2 = pyleo.Series(
            time=t,
            value=pyleo.utils.gen_ts(model="colored_noise", t=t, alpha=1.0, seed=4)[1],
            label="s2",
            verbose=False,
        )
        psds = pyleo.MultiplePSD([s1.spectral(method="mtm"), s2.spectral(method="mtm")])
        fig, ax = psds.plot(plot_beta=True)
        assert len(ax.lines) == 2
        pyleo.closefig(fig)


class TestUiMultiplePsdPlotEnvelope:
    """Tests for MultiplePSD.plot_envelope()"""

    def test_plot_envelope_t0(self, gen_ts):
        """Test MultiplePSD.plot_envelope() of a list of colored noise"""
        alphas = np.arange(0.5, 1.5, 0.1)
        series_list = []
        for idx, alpha in enumerate(alphas):
            series_list.append(gen_ts(nt=1000, alpha=alpha))

        ts_surrs = pyleo.MultipleSeries(series_list=series_list)
        psds = ts_surrs.spectral(method="mtm")
        fig, ax = psds.plot_envelope()
        pyleo.closefig(fig)

    def test_plot_envelope_t1_after_beta_est(self):
        """Test MultiplePSD.plot_envelope() does not leak member beta lines"""
        t = np.arange(256)
        psd_list = [
            pyleo.Series(
                time=t,
                value=pyleo.utils.gen_ts(model="colored_noise", t=t, alpha=1.0, seed=i)[1],
                verbose=False,
            ).spectral(method="mtm")
            for i in range(4)
        ]
        psds_beta = pyleo.MultiplePSD(psd_list).beta_est()
        fig, ax = psds_beta.plot_envelope(members_plot_num=2, seed=0)
        # 2 member curves + 1 dummy legend handle + 1 median curve = 4 lines (no rogue dashed beta lines)
        assert len(ax.lines) == 4
        assert all(ln.get_linestyle() != "--" for ln in ax.lines)
        pyleo.closefig(fig)


class TestUiMultiplePsdPlotTraces:
    """Tests for MultiplePSD.plot_traces()"""

    def test_plot_traces_t0(self, multipleseries_science):
        """Test MultiplePSD.plot_traces() of a list of colored noise"""
        ts_surrs = multipleseries_science
        psds = ts_surrs.spectral()
        fig, _ = psds.plot_traces()
        pyleo.closefig(fig)

    def test_plot_traces_t1(self, ensembleseries_science):
        """Test MultiplePSD.plot_traces() with different numbers of traces"""

        ts_surrs = ensembleseries_science
        psds = ts_surrs.spectral()
        fig, _ = psds.plot_traces(num_traces=5)
        pyleo.closefig(fig)

    def test_plot_traces_t2_plot_beta_option(self):
        """Test MultiplePSD.plot_traces() defaults plot_beta=False and supports plot_beta=True"""
        t = np.arange(256)
        psd_list = [
            pyleo.Series(
                time=t,
                value=pyleo.utils.gen_ts(model="colored_noise", t=t, alpha=1.0, seed=i)[1],
                verbose=False,
            ).spectral(method="mtm")
            for i in range(3)
        ]
        psds_beta = pyleo.MultiplePSD(psd_list).beta_est()

        fig_off, ax_off = psds_beta.plot_traces(num_traces=2, seed=0)
        # 2 traces + 1 dummy legend line = 3 lines
        assert len(ax_off.lines) == 3
        pyleo.closefig(fig_off)

        fig_on, ax_on = psds_beta.plot_traces(
            num_traces=2, seed=0, plot_beta=True, beta_kwargs={"linewidth": 2}
        )
        # 2 traces + 2 beta lines + 1 dummy legend line = 5 lines
        assert len(ax_on.lines) == 5
        pyleo.closefig(fig_on)
