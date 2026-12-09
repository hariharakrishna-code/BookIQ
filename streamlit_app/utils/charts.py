import plotly.graph_objects as go


PRIMARY = "#6366F1"
SECONDARY = "#2DD4BF"
BACKGROUND = "#0B1120"
PANEL = "#172033"
TEXT = "#F8FAFC"
MUTED = "#94A3B8"

CHART_COLORS = [
    "#818CF8",
    "#2DD4BF",
    "#F59E0B",
    "#F472B6",
    "#38BDF8",
    "#A78BFA"
]


def style_chart(fig, title=None, height=420):

    fig.update_layout(
        template="plotly_dark",
        title=title,
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="Arial, sans-serif",
            color=TEXT,
            size=13
        ),
        colorway=CHART_COLORS,
        margin=dict(
            l=35,
            r=25,
            t=65 if title else 30,
            b=40
        ),
        hoverlabel=dict(
            bgcolor=PANEL,
            font_color=TEXT
        ),
        legend=dict(
            bgcolor="rgba(0,0,0,0)"
        )
    )

    fig.update_xaxes(
        gridcolor="#253247",
        zerolinecolor="#334155"
    )

    fig.update_yaxes(
        gridcolor="#253247",
        zerolinecolor="#334155"
    )

    return fig


def empty_chart(message="No data available"):

    fig = go.Figure()

    fig.add_annotation(
        text=message,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font=dict(color=MUTED, size=15)
    )

    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)

    return style_chart(fig, height=300)