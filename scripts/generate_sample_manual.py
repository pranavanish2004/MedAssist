"""Generate a synthetic medical device service manual PDF for demos and tests.

Usage:
    python scripts/generate_sample_manual.py [output_path]

The device is fictional. The manual is deliberately realistic in structure (specifications,
alarm codes, troubleshooting, maintenance schedule, safety warnings) so the RAG pipeline can be
exercised without redistributing copyrighted manufacturer documentation.
"""

from __future__ import annotations

import sys
from pathlib import Path

try:
    import pymupdf as fitz  # PyMuPDF >= 1.24.3

except ImportError:  # pragma: no cover - older PyMuPDF releases
    import fitz

DEFAULT_OUTPUT = Path(__file__).resolve().parent.parent / "data" / "samples" / "MX-500_Infusion_Pump_Service_Manual.pdf"

PAGES: list[tuple[str, list[str]]] = [
    (
        "MX-500 Volumetric Infusion Pump — Technical Service Manual",
        [
            "Document number: MX500-TSM Rev. C",
            "Manufacturer: Northwind Medical Systems (fictional device)",
            "Applies to: MX-500 (all serial numbers from 2019 onward)",
            "",
            "WARNING: Service procedures in this manual are intended for trained biomedical",
            "service personnel only. Read Section 9 Safety Instructions before opening the device.",
            "",
            "Revision history",
            "Rev. A  Initial release",
            "Rev. B  Added air-in-line alarm procedure and 12-month maintenance table",
            "Rev. C  Updated battery replacement interval and cleaning instructions",
        ],
    ),
    (
        "1. Device Overview",
        [
            "The MX-500 is a volumetric infusion pump intended for controlled delivery of",
            "intravenous fluids in clinical environments. It supports continuous infusion,",
            "intermittent infusion and secondary (piggyback) delivery.",
            "",
            "Main subsystems:",
            "- Peristaltic pump mechanism with occlusion pressure sensor",
            "- Air-in-line ultrasonic sensor located below the drip chamber",
            "- Front panel display with membrane keypad and audible alarm transducer",
            "- Rechargeable lithium-ion battery pack (part BP-500)",
            "- AC power supply module (100-240 V, 50/60 Hz)",
            "",
            "The device performs a power-on self-test (POST) each time it is switched on.",
        ],
    ),
    (
        "2. Technical Specifications",
        [
            "Flow rate range: 0.1 to 999 mL/h, in 0.1 mL/h increments",
            "Flow accuracy: +/- 5 percent over 24 hours at 25 mL/h",
            "Occlusion alarm threshold: 300 mmHg (adjustable 100 to 500 mmHg)",
            "Air-in-line detection: single bubble greater than 0.05 mL",
            "Battery: lithium-ion, 11.1 V, 4.8 Ah, part number BP-500",
            "Battery runtime: 6 hours at 125 mL/h on a new, fully charged pack",
            "Battery recharge time: 4 hours from fully depleted",
            "Operating temperature: 5 to 40 degrees Celsius",
            "Storage temperature: -20 to 50 degrees Celsius",
            "Operating humidity: 20 to 90 percent relative humidity, non-condensing",
            "Dimensions: 240 x 180 x 120 mm",
            "Weight: 3.2 kg including battery",
            "Ingress protection rating: IP24",
        ],
    ),
    (
        "3. Operating Instructions and Self-Test",
        [
            "3.1 Power-on self-test",
            "When the device is switched on it runs a self-test that verifies the display,",
            "the alarm transducer, the air sensor and the occlusion sensor.",
            "",
            "Self-test sequence:",
            "1. All display segments illuminate for 2 seconds.",
            "2. The alarm sounds a short beep at 70 dBA.",
            "3. The air-in-line sensor reports its baseline value.",
            "4. The occlusion sensor performs a pressure zero calibration.",
            "5. The battery state of charge is displayed.",
            "",
            "If any self-test step fails the device enters a locked state and displays a",
            "self-test failure code. The pump must not be used until service is complete.",
            "",
            "3.2 Priming",
            "Prime the administration set before connecting it to the patient line. Confirm",
            "that no air remains in the tubing above the air sensor.",
        ],
    ),
    (
        "4. Alarms and Error Codes",
        [
            "Alarm priority: high priority alarms are red and require immediate action;",
            "medium priority alarms are amber; low priority alarms are informational.",
            "",
            "Table 4-1 Documented alarm codes",
            "",
            "E-101  Occlusion detected in the patient line.",
            "       The downstream pressure exceeded the configured occlusion threshold.",
            "",
            "E-102  Air detected in the infusion line.",
            "       The air-in-line sensor detected a bubble larger than 0.05 mL.",
            "",
            "E-204  Battery low.",
            "       Battery capacity is below 10 percent while the pump is running on battery.",
            "",
            "E-310  Door open during infusion.",
            "       The pump door was opened while an infusion was active.",
            "",
            "E-500  Self-test failure.",
            "       A sensor or the alarm transducer failed the power-on self-test.",
        ],
    ),
    (
        "5. Troubleshooting Procedures",
        [
            "5.1 E-101 Occlusion troubleshooting",
            "1. Stop the infusion and clamp the line.",
            "2. Inspect the administration set for kinked tubing, closed clamps or a",
            "   thrombosed catheter, and correct the cause.",
            "3. Verify that the occlusion pressure threshold matches the clinical order.",
            "4. Press the SILENCE key, then restart the infusion and confirm that pressure",
            "   remains below the threshold.",
            "5. If E-101 recurs without a visible cause, remove the pump from service and",
            "   perform the occlusion sensor calibration described in Section 8.4.",
            "",
            "5.2 E-102 Air-in-line troubleshooting",
            "1. Stop the infusion immediately and clamp the line.",
            "2. Inspect the tubing between the drip chamber and the pump for visible air.",
            "3. Remove the air by repriming the administration set.",
            "4. Press the SILENCE key and restart the infusion.",
            "5. If the alarm reappears, verify that the tubing is fully seated in the air",
            "   sensor channel.",
            "",
            "5.3 E-310 Door open troubleshooting",
            "1. Close the pump door fully until the latch clicks.",
            "2. Confirm that the administration set is routed in the correct channel.",
            "3. Restart the infusion.",
        ],
    ),
    (
        "6. Preventive Maintenance Schedule",
        [
            "Table 6-1 Scheduled preventive maintenance",
            "",
            "Before each use:",
            "- Visual inspection of housing, display and tubing channel.",
            "- Verify that the battery state of charge is above 25 percent.",
            "- Confirm that the alarm sounds during the power-on self-test.",
            "",
            "Every 6 months:",
            "- Clean the air-in-line sensor window with a soft lint-free swab.",
            "- Inspect the AC power cord and strain relief for damage.",
            "- Verify occlusion alarm activation at 300 mmHg using a service test set.",
            "",
            "Every 12 months:",
            "- Perform a full flow accuracy verification at 25 mL/h and 125 mL/h.",
            "- Replace the battery pack BP-500 if capacity is below 80 percent of nominal.",
            "- Verify electrical safety: protective earth resistance below 0.2 ohm and",
            "  leakage current below 100 microamps.",
            "",
            "Every 24 months:",
            "- Replace the pump door latch assembly.",
            "- Replace the air-in-line sensor module.",
        ],
    ),
    (
        "7. Cleaning and Disinfection",
        [
            "7.1 Cleaning",
            "1. Switch the pump off and disconnect it from AC power.",
            "2. Wipe the exterior with a soft cloth dampened with mild detergent solution.",
            "3. Do not allow liquid to enter the tubing channel, the air sensor or the",
            "   battery compartment.",
            "4. Dry the surface with a lint-free cloth.",
            "",
            "7.2 Disinfection",
            "Use only disinfectants approved for the device: 70 percent isopropyl alcohol or",
            "a quaternary ammonium wipe. Do not use chlorine bleach, acetone or abrasive",
            "cleaners, which damage the display and housing.",
            "",
            "7.3 Sterilisation",
            "The MX-500 is not designed to be sterilised by autoclave, ethylene oxide or",
            "radiation. Sterilisation voids the warranty.",
        ],
    ),
    (
        "8. Component Replacement",
        [
            "8.1 Battery pack replacement (part BP-500)",
            "1. Switch the pump off and disconnect AC power.",
            "2. Open the battery compartment cover on the rear of the device.",
            "3. Disconnect the battery connector and remove the battery pack.",
            "4. Install the new BP-500 pack and reconnect the connector.",
            "5. Close the compartment cover and charge the new pack for 4 hours.",
            "",
            "8.2 Fuse replacement",
            "The AC inlet fuse is a 2 A time-lag fuse. Replacing the fuse requires opening the",
            "power supply enclosure and is a safety-critical task. Only qualified service",
            "personnel may replace it, and only after the device has been disconnected from",
            "mains power for at least 5 minutes.",
            "",
            "8.3 Pump door latch assembly replacement",
            "Refer to service kit SK-500-02. Remove the two Torx T10 screws securing the",
            "latch, replace the assembly and verify door detection with the self-test.",
            "",
            "8.4 Occlusion sensor calibration",
            "Calibration requires a calibrated pressure test set. Enter service mode by",
            "holding SILENCE and START while switching the device on, then follow the",
            "on-screen calibration prompts.",
        ],
    ),
    (
        "9. Safety Instructions",
        [
            "9.1 Electrical safety",
            "WARNING: Hazardous voltage is present inside the power supply enclosure.",
            "Disconnect the device from mains power before removing any cover.",
            "",
            "9.2 General warnings",
            "- The MX-500 must not be used as the sole monitoring device for critical therapy.",
            "- Use only administration sets approved for volumetric pumps.",
            "- Do not bypass or defeat the air-in-line sensor or the door interlock.",
            "- Do not use the pump if the self-test fails or the alarm does not sound.",
            "",
            "9.3 Escalation",
            "If a fault cannot be resolved using the documented troubleshooting procedures,",
            "remove the device from service, tag it as defective and contact Northwind Medical",
            "Systems technical support or a qualified biomedical engineer.",
        ],
    ),
]


def build_manual(output_path: Path = DEFAULT_OUTPUT) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    document = fitz.open()
    for page_number, (heading, lines) in enumerate(PAGES, start=1):
        page = document.new_page(width=595, height=842)  # A4 portrait
        margin_x, y = 56, 70

        page.insert_text(
            (margin_x, y),
            heading,
            fontsize=16 if page_number == 1 else 14,
            fontname="hebo",
            color=(0.04, 0.15, 0.27),
        )
        y += 16
        page.draw_line(fitz.Point(margin_x, y), fitz.Point(595 - margin_x, y), color=(0.7, 0.78, 0.87))
        y += 26

        for line in lines:
            page.insert_text((margin_x, y), line, fontsize=9.5, fontname="helv", color=(0.11, 0.17, 0.23))
            y += 15

        footer = f"MX-500 Technical Service Manual · MX500-TSM Rev. C · Page {page_number} of {len(PAGES)}"
        page.insert_text((margin_x, 806), footer, fontsize=8, fontname="helv", color=(0.42, 0.47, 0.53))

    document.set_metadata(
        {
            "title": "MX-500 Volumetric Infusion Pump — Technical Service Manual",
            "author": "Northwind Medical Systems",
            "subject": "Service and troubleshooting documentation (synthetic demo)",
            "keywords": "infusion pump, service manual, alarms, preventive maintenance",
        }
    )
    document.save(output_path)
    document.close()
    return output_path


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUTPUT
    path = build_manual(target)
    print(f"Wrote {path} ({path.stat().st_size / 1024:.1f} KB, {len(PAGES)} pages)")
