"""
Example: Add custom training data to RAG database programmatically
"""
from rag_engine import RAGEngine

rag = RAGEngine()

# Define your accurate product/service data - formatted as chunks
chunks = [
    {
        "text": """UDM100 De-panelling System - Smart Solution for Semicon Packaging

The UDM100 is a high-performance de-panelling system that uses ultrasonic technique for separating electronic components from wafer tape.

Key Features:
• Ultrasonic depanelling technology
• High-performance and low-stress operation
• Consistent quality and maximum productivity

Technical Specifications:
- Dimensions (W x D x H): 1500 x 1000 x 2000mm
- Weight (Net): 1000kg
- Power Consumption: 2.4KVA
- Operating Temperature: 20-30°C
- Humidity: 18-70% RH (Non-condensing)
- CDA (Compressed Dry Air): 6 Bar 200L/M
- Wafer Ring Sizes: 8" and 12"
- Ring Handling: Gripper
- Conversion Time (Standard): 5 minutes
- ESD Material: YES
- ESD Air Circulation: YES
- Canister Size: 1.5" width & 3" width

Voltage: 240VAC Single Phase
Frequency: 50/60 Hz

The system provides fast, reliable, and low-stress depaneling which ensures maximum productivity and quality for integrated circuit packaging operations.""",
        "section": "De-panelling Systems",
        "title": "UDM100",
        "metadata": {
            "title": "UDM100",
            "section": "De-panelling Systems",
            "url": "https://estechs.com/products/udm100"
        }
    },
    {
        "text": """EWS300 Advanced Wafer Inspection System

The EWS300 is a state-of-the-art microscopic wafer inspection and optical analysis system for the semiconductor industry.

Key Features:
• Advanced optical inspection capabilities
• Macro defect detection and analysis
• Wafer mapping and SPC analysis
• KLARF output format support
• Automated wafer handling with dual-arm robot

Technical Specifications:
- Inspection Type: Microscopic wafer inspection
- Defect Detection: Macro defect inspection
- Output Formats: Wafer Map, SPC Analysis Report, KLARF
- Wafer Handling: Twin Arms Wafer Robot with Slot Sensor
- Wafer Cassettes: Standard Cassettes (Entegris, Empak, Fluoroware, FOUP Optional)
- Factory Automation: SECS/GEM compatible
- Applications: SC, CW, WLCSP, LED, Si, GaN, GaAs, BGA, MLP, SON, QFN, DFN

The EWS300 is designed for high-volume semiconductor manufacturing with precision defect detection and comprehensive quality reporting.""",
        "section": "Wafer Inspection Systems",
        "title": "EWS300",
        "metadata": {
            "title": "EWS300",
            "section": "Wafer Inspection Systems",
            "url": "https://estechs.com/products/ews300"
        }
    },
    {
        "text": """ESTechs Material Solutions & Services

ESTechs offers comprehensive material solutions for semiconductor manufacturing and testing:

Functional Films:
• FAM (Film Assist Molding) Release Film
• High-temperature tape for semiconductor applications
• Wire bonder machine compatible materials

Chemical Solutions:
• Clean Dice solutions
• Laser sawing solutions
• Flux cleaner products
• Slurry solutions for precision processing

Test Division Products:
• SRC Silicone Rubber Contact (GF Socket)
• Stamped Spring Probe with one-piece housing socket
• ESD-related products and services

Thermal Heat Solutions:
• Thermal Spread Sheet
• Double-side thermal tape
• High-temperature materials

Each solution is engineered for semiconductor equipment compatibility and manufacturing reliability.""",
        "section": "Material Solutions & Services",
        "title": "Material Solutions",
        "metadata": {
            "title": "Material Solutions",
            "section": "Material Solutions & Services",
            "url": "https://estechs.com/services/material-solutions"
        }
    }
]

# Store the chunks using the built-in method
print("Adding custom training data to RAG database...\n")
source_url = "https://estechs.com/curated-products"

try:
    rag._store_chunks(chunks, source_url)
    print(f"  ✓ Stored {len(chunks)} chunks\n")
except Exception as e:
    print(f"  ✗ Error storing chunks: {e}\n")

# Show final stats
stats = rag.get_stats()
print(f"\n{'='*60}")
print(f"✓ Database Updated!")
print(f"{'='*60}")
print(f"Total chunks: {stats['total_chunks']}")
print(f"Sources: {len(stats['sources'])}")
for s in stats['sources']:
    print(f"  - {s}")
