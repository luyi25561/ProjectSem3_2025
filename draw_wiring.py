"""Draw the planned FC-28 -> MCP3008 -> Raspberry Pi wiring diagram.

The Raspberry Pi has no analogue input, so the FC-28 analogue output (AO) is
digitised by an MCP3008 10-bit ADC over SPI0. The FC-28 digital output (DO) is
not used in this project.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

FIGURE_FILE = "wiring_diagram.png"


def block(ax, x, y, width, height, title, lines, facecolor="#ffffff"):
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        linewidth=1.4,
        edgecolor="#333333",
        facecolor=facecolor,
        zorder=2,
    )
    ax.add_patch(patch)
    ax.text(
        x + width / 2,
        y + height - 0.28,
        title,
        ha="center",
        va="top",
        fontsize=10.5,
        fontweight="bold",
        zorder=3,
    )
    ax.text(
        x + 0.18,
        y + height - 0.62,
        "\n".join(lines),
        ha="left",
        va="top",
        fontsize=8.2,
        linespacing=1.35,
        zorder=3,
    )


def arrow(ax, start, end, color="#1f4e79", style="-|>", linestyle="-"):
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops=dict(
            arrowstyle=style,
            color=color,
            linewidth=1.25,
            linestyle=linestyle,
            shrinkA=0,
            shrinkB=0,
        ),
        zorder=1,
    )


def main() -> None:
    fig, ax = plt.subplots(figsize=(12, 6.0), dpi=300)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7.2)
    ax.axis("off")

    ax.text(
        6,
        6.95,
        "Planned wiring: FC-28 probe, MCP3008 ADC and Raspberry Pi 4B",
        ha="center",
        va="center",
        fontsize=14,
        fontweight="bold",
    )

    # Power rails.
    ax.plot([0.6, 11.4], [6.35, 6.35], color="#c0392b", linewidth=1.4)
    ax.text(0.65, 6.48, "3.3 V", color="#c0392b", fontsize=9, fontweight="bold")
    ax.plot([0.6, 11.4], [0.62, 0.62], color="#555555", linewidth=1.4)
    ax.text(0.65, 0.33, "GND", color="#555555", fontsize=9, fontweight="bold")

    # Blocks.
    block(
        ax,
        0.75,
        1.65,
        2.75,
        3.85,
        "FC-28 soil moisture sensor",
        [
            "VCC  ->  3.3 V",
            "GND  ->  GND",
            "AO   ->  MCP3008 CH0",
            "DO   ->  not used",
            "",
            "Two probes inserted in soil",
        ],
        facecolor="#eaf2f8",
    )
    block(
        ax,
        4.25,
        1.65,
        3.0,
        3.85,
        "MCP3008 (10-bit ADC)",
        [
            "VDD, VREF  ->  3.3 V",
            "AGND, DGND ->  GND",
            "CH0        <-  FC-28 AO",
            "CLK        <-  GPIO11 (SCLK)",
            "DOUT       ->  GPIO9  (MISO)",
            "DIN        <-  GPIO10 (MOSI)",
            "CS/SHDN    <-  GPIO8  (CE0)",
        ],
        facecolor="#fef5e7",
    )
    block(
        ax,
        7.85,
        1.65,
        3.4,
        3.85,
        "Raspberry Pi 4B",
        [
            "3.3 V, GND",
            "GPIO11  SCLK",
            "GPIO9   MISO",
            "GPIO10  MOSI",
            "GPIO8   CE0",
            "",
            "SPI0 bus, channel 0",
        ],
        facecolor="#e8f8f5",
    )

    # FC-28 to ADC.
    arrow(ax, (3.50, 4.00), (4.25, 4.00))
    ax.text(3.86, 4.18, "AO", ha="center", fontsize=8.5)

    # Power connections from rails. The Pi supplies the 3.3 V and GND rails.
    for x in (1.35, 2.65):
        arrow(ax, (x, 6.35), (x, 5.50), color="#c0392b")
    for x in (4.85, 6.55):
        arrow(ax, (x, 6.35), (x, 5.50), color="#c0392b")
    for x in (1.35, 2.65, 4.85, 6.55):
        ax.plot([x, x], [0.62, 1.65], color="#555555", linewidth=1.25, zorder=1)
    ax.plot([9.55, 9.55], [5.50, 6.35], color="#c0392b", linewidth=1.4, zorder=1)
    ax.plot([9.55, 9.55], [0.62, 1.65], color="#555555", linewidth=1.4, zorder=1)
    ax.text(9.62, 5.92, "3.3 V", color="#c0392b", fontsize=7.8, va="center")
    ax.text(9.62, 1.15, "GND", color="#555555", fontsize=7.8, va="center")

    # SPI connections between ADC and Pi.
    spi_rows = [
        (4.55, "CLK", "GPIO11", "left"),
        (4.10, "DOUT", "GPIO9", "right"),
        (3.65, "DIN", "GPIO10", "left"),
        (3.20, "CS/SHDN", "GPIO8", "left"),
    ]
    for y, adc_label, pi_label, direction in spi_rows:
        if direction == "right":
            arrow(ax, (7.25, y), (7.85, y), color="#1f4e79")
        else:
            arrow(ax, (7.85, y), (7.25, y), color="#1f4e79")
        ax.text(7.55, y + 0.13, adc_label, ha="center", fontsize=7.2)

    ax.text(
        6.0,
        0.95,
        "MCP3008 VDD and VREF are tied to the 3.3 V rail; AGND and DGND are tied to GND.\n"
        "The FC-28 digital output (DO) is left unconnected; the analogue output (AO) is recorded.",
        ha="center",
        va="center",
        fontsize=8.2,
        color="#333333",
    )

    fig.tight_layout()
    fig.savefig(FIGURE_FILE, bbox_inches="tight", dpi=300)
    print(f"Saved {FIGURE_FILE}")


if __name__ == "__main__":
    main()
