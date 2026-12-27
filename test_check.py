from io import StringIO

import pytest

from check import evaluate, read_log, save_report

HEADER = "time_s,reference_bar,current_ma\n"


@pytest.mark.parametrize(
    "line", ["", "0,0,", "0,0,inf", "-1,0,4", "0,11,20", "0,0,4\n0,1,6", "0,bad,4"]
)
def test_invalid(line):
    with pytest.raises(ValueError):
        read_log(StringIO(HEADER + line))


@pytest.mark.parametrize(
    "ref,ma,status",
    [
        (0, 4, "PASS"),
        (10, 20, "PASS"),
        (6, 13.68, "PASS"),
        (6, 13.52, "PASS"),
        (6, 13.69, "FAIL"),
        (0, 0, "SIGNAL"),
        (10, 22, "SIGNAL"),
    ],
)
def test_limits(ref, ma, status):
    assert (
        evaluate(read_log(StringIO(HEADER + f"0,{ref},{ma}"))).status.iloc[0] == status
    )


def test_example(tmp_path):
    rows = evaluate(read_log("bench.csv"))
    assert rows.loc[rows.status == "FAIL", "time_s"].tolist() == [20]
    assert rows.error_bar.max() == pytest.approx(0.125)
    save_report(rows, tmp_path)
    assert (tmp_path / "protocol.csv").read_text().count("PASS") == 10
