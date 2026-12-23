"""Run once from C:\\vaidh:  python apply_ui.py   (backup: app.py.bak)"""
import re
from pathlib import Path

app = Path("app.py")
src = original = app.read_text(encoding="utf-8")


def sub(pattern, repl, flags=0):
    global src
    src, n = re.subn(pattern, repl, src, flags=flags)
    if n != 1:
        raise SystemExit(f"Nothing changed. Expected 1 match, found {n}: {pattern}")


def chart(start, var, call):
    sub(rf"^( *){re.escape(start)}.*?^ *\w+\.altair_chart\({var},[^\n]*\n",
        lambda m: f"{m[1]}{call}\n", re.M | re.S)


chart("ent_chart = (", "ent_chart", 'ui.hbar(ent_df, "Count", "Type", "entities", box=c2)')
chart("bar = (", "bar", 'ui.gbar(avg_df, "Method", "Score", "Metric", "retrieval")')
chart("rr_chart = (", "rr_chart", 'ui.gbar(pd.DataFrame(rr_rows), "Ranking", "Score", "Metric", "rerank")')
chart("hm_base = alt.Chart", "hm", 'ui.heat(pd.DataFrame(hm_rows), "mrr")')
chart("c_chart = (", "c_chart", 'ui.donut(cdf, "claims")')
chart("rc_chart = (", "rc_chart", 'ui.hbar(rc_df, "Spans", "Role", "roles")')
chart('if model_view == "Both":', "f1_chart", "ui.f1_views(f1_df, role_order)")
chart("y_scale = alt.Scale", "p_chart", 'ui.gbar(p_df, "Version", "Latency (ms)", "Metric", "latency", log=use_log)')

sub(r"import altair as alt\n", "")
sub(r"from vaidh import graph as G\n", "from vaidh import graph as G\nfrom vaidh import ui\n")
sub(r"# -+ Sidebar\n", lambda m: "ui.style()\n\n" + m[0])
# Stop one client's typed or petition-derived question showing under the other client
sub(r'    SCOPE = f"matter-\{CLIENT\.lower\(\)\}"\n',
    lambda m: m[0] + '    if st.session_state.get("_client") != CLIENT:\n'
                     '        st.session_state["_client"] = CLIENT\n'
                     '        st.session_state.pop("q", None)\n')
sub(r'delta=f"\+\{ft_f1 - init_f1:\.3f\}"', 'delta=f"{ft_f1 - init_f1:+.3f}"')

compile(src, "app.py", "exec")
Path("app.py.bak").write_text(original, encoding="utf-8")
app.write_text(src, encoding="utf-8")
print("Done. Run: streamlit run app.py")