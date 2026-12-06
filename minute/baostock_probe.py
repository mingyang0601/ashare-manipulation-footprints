"""How far back do BaoStock's free 5-minute bars go? Writes baostock_probe.txt next to this file."""
import pathlib

import baostock as bs

out = pathlib.Path(__file__).with_name("baostock_probe.txt")
lines = []
lg = bs.login()
lines.append(f"login: {lg.error_code} {lg.error_msg}")
for code in ("sh.600808", "sz.000001"):
    for day in ("2010-06-15", "2016-06-15", "2019-06-14", "2020-06-15", "2021-06-15", "2024-06-14"):
        rs = bs.query_history_k_data_plus(code, "date,time,code,open,high,low,close,volume,amount",
                                          start_date=day, end_date=day, frequency="5", adjustflag="3")
        n = 0
        while rs.error_code == "0" and rs.next():
            rs.get_row_data()
            n += 1
        lines.append(f"{code} 5min {day}: err={rs.error_code} bars={n}")
bs.logout()
out.write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
