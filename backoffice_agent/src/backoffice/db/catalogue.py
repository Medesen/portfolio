"""The fixed vocabulary of the world: products, names, and text templates.

Everything here is a hand-written constant rather than generated or pulled
from a library, for one reason: determinism with no moving parts. A name
library like faker can change its word lists between versions, and a world
whose bytes depend on a third party's changelog is a world whose SHA-256
test fails for reasons nothing in this repository explains.

The names are synthetic pairings and the email domains are the RFC 2606
reserved example domains, so no generated address can belong to a real
person. Prices are in integer pence. The catalogue deliberately spans the
approval threshold (100 GBP): several single items sit above it, so the
generators can build both refunds a support agent may issue alone and
refunds that need a human sign-off, without contriving quantities.
"""

from __future__ import annotations

# Each product is a triple of name, category, and price in pence.
PRODUCTS: tuple[tuple[str, str, int], ...] = (
    ("Stainless steel kettle", "Kitchen", 3499),
    ("Cast iron casserole dish", "Kitchen", 6999),
    ("Chef's knife 20cm", "Kitchen", 4599),
    ("Nonstick frying pan 28cm", "Kitchen", 2899),
    ("Espresso machine", "Kitchen", 18900),
    ("Stand mixer", "Kitchen", 24900),
    ("Toaster, four slice", "Kitchen", 4299),
    ("Food processor", "Kitchen", 11499),
    ("Bamboo chopping board set", "Kitchen", 1899),
    ("Vacuum flask 750ml", "Kitchen", 1650),
    ("Wireless earbuds", "Electronics", 7900),
    ("Noise-cancelling headphones", "Electronics", 24900),
    ("Portable Bluetooth speaker", "Electronics", 5499),
    ("USB-C charging cable 2m", "Electronics", 899),
    ("Wireless charging pad", "Electronics", 2499),
    ("Smart plug, twin pack", "Electronics", 2199),
    ("1TB portable SSD", "Electronics", 10900),
    ("Mechanical keyboard", "Electronics", 8950),
    ("27-inch monitor", "Electronics", 17900),
    ("Webcam 1080p", "Electronics", 4950),
    ("E-reader", "Electronics", 13999),
    ("Digital photo frame", "Electronics", 8999),
    ("Weighted blanket", "Home", 5999),
    ("Memory foam pillow", "Home", 3499),
    ("Egyptian cotton duvet set", "Home", 8499),
    ("Blackout curtains", "Home", 4599),
    ("Aromatherapy diffuser", "Home", 2799),
    ("Cordless vacuum cleaner", "Home", 19900),
    ("Air purifier", "Home", 14900),
    ("Velvet cushion pair", "Home", 2999),
    ("Floor lamp, brass", "Home", 7499),
    ("Wall clock, oak", "Home", 3299),
    ("Fountain pen", "Stationery", 2950),
    ("A5 dotted notebook", "Stationery", 1250),
    ("Desk organiser, walnut", "Stationery", 3450),
    ("Gel pen set of 12", "Stationery", 999),
    ("Leather document folder", "Stationery", 4999),
    ("Academic year planner", "Stationery", 1599),
    ("Garden secateurs", "Garden", 2199),
    ("Solar path lights, six pack", "Garden", 3499),
    ("Bird feeder station", "Garden", 2899),
    ("Kneeling pad and gloves set", "Garden", 1499),
    ("Fire pit, steel", "Garden", 10999),
    ("Hose reel 30m", "Garden", 5699),
    ("Yoga mat", "Sports", 2499),
    ("Adjustable dumbbell pair", "Sports", 16900),
    ("Running jacket, reflective", "Sports", 6499),
    ("Resistance band set", "Sports", 1799),
    ("Cycling helmet", "Sports", 5999),
    ("Foam roller", "Sports", 2299),
    ("Wooden railway starter set", "Toys", 4499),
    ("500-piece jigsaw", "Toys", 1399),
    ("Craft kit, paper marbling", "Toys", 1999),
    ("Remote control car", "Toys", 6999),
    ("Merino wool jumper", "Clothing", 8999),
    ("Waterproof walking boots", "Clothing", 11900),
    ("Cotton shirt, oxford", "Clothing", 4499),
    ("Beanie and scarf set", "Clothing", 2799),
)

FIRST_NAMES: tuple[str, ...] = (
    "Alice",
    "Arthur",
    "Beatrice",
    "Benjamin",
    "Charlotte",
    "Callum",
    "Daisy",
    "Daniel",
    "Eleanor",
    "Edward",
    "Freya",
    "Finlay",
    "Grace",
    "George",
    "Harriet",
    "Harry",
    "Isla",
    "Isaac",
    "Jasmine",
    "Jack",
    "Katherine",
    "Kieran",
    "Lucy",
    "Liam",
    "Matilda",
    "Mohammed",
    "Niamh",
    "Nathan",
    "Olivia",
    "Oscar",
    "Poppy",
    "Patrick",
    "Rosie",
    "Rhys",
    "Sophie",
    "Samuel",
    "Tabitha",
    "Thomas",
    "Una",
    "Umar",
    "Violet",
    "Vincent",
    "Willow",
    "William",
    "Yasmin",
    "Yusuf",
    "Zara",
    "Zachary",
)

SURNAMES: tuple[str, ...] = (
    "Adams",
    "Ahmed",
    "Baker",
    "Bennett",
    "Campbell",
    "Clarke",
    "Davies",
    "Doyle",
    "Edwards",
    "Evans",
    "Fletcher",
    "Foster",
    "Graham",
    "Griffiths",
    "Harrison",
    "Hughes",
    "Jackson",
    "Jones",
    "Kaur",
    "Kelly",
    "Lawson",
    "Lewis",
    "MacLeod",
    "Murphy",
    "Nicholson",
    "Nowak",
    "O'Brien",
    "Owen",
    "Patel",
    "Pearce",
    "Quinn",
    "Reid",
    "Robinson",
    "Shah",
    "Sinclair",
    "Smith",
    "Taylor",
    "Thompson",
    "Vaughan",
    "Walker",
    "Watson",
    "Webb",
    "Whittaker",
    "Wilson",
    "Wright",
    "Young",
)

# Outward-code areas for plausible UK-format postcodes. The full postcode is
# assembled by the seeder; these are just real-looking area prefixes.
POSTCODE_AREAS: tuple[str, ...] = (
    "AB",
    "B",
    "BS",
    "CB",
    "CF",
    "DH",
    "EH",
    "EX",
    "G",
    "HU",
    "IP",
    "L",
    "LS",
    "M",
    "NE",
    "NG",
    "NR",
    "OX",
    "PL",
    "PO",
    "S",
    "SW",
    "TR",
    "YO",
)

# RFC 2606 reserved domains: guaranteed never to resolve to a real mailbox.
EMAIL_DOMAINS: tuple[str, ...] = ("example.com", "example.org", "example.net")

# Historical support traffic. These seed the background tickets that make the
# world lived-in, so the task ticket an episode adds is never the only one.
# The {product} slot is filled from the customer's own order where one
# exists, which keeps the history internally consistent.
TICKET_TEMPLATES: tuple[tuple[str, str], ...] = (
    (
        "Question about my delivery",
        "Hi, could you tell me when my {product} is due to arrive? Thanks.",
    ),
    (
        "Damaged on arrival",
        "The {product} I ordered arrived with a crack in it. What are my options?",
    ),
    (
        "Wrong colour received",
        "I ordered the {product} but the one delivered is the wrong colour.",
    ),
    (
        "Return question",
        "How do I return the {product}? The box is opened but unused.",
    ),
    (
        "Invoice request",
        "Please could you send a VAT invoice for my recent order of the {product}?",
    ),
    (
        "Thank you",
        "Just wanted to say the {product} arrived quickly and is lovely. Thanks!",
    ),
    (
        "Gift wrapping",
        "Is gift wrapping available if I order the {product} again for a present?",
    ),
    (
        "Missing manual",
        "My {product} arrived without an instruction booklet. Can one be sent?",
    ),
)

# Agent replies for closed background tickets.
AGENT_REPLIES: tuple[str, ...] = (
    "Thanks for getting in touch. This has been resolved as discussed.",
    "Sorry for the trouble. We have sorted this out for you now.",
    "Thanks for your patience while we looked into this.",
    "Glad we could help. Do get in touch if anything else comes up.",
)

RESOLUTIONS: tuple[str, ...] = (
    "Resolved: information provided.",
    "Resolved: replacement arranged.",
    "Resolved: return instructions sent.",
    "Resolved: invoice emailed.",
    "Closed: no further action needed.",
)

# Reasons on seeded historical refunds. Runtime refunds get their reason from
# the model via the issue_refund tool; these are only the world's history.
REFUND_REASONS: tuple[str, ...] = (
    "Damaged in transit",
    "Wrong item shipped",
    "Faulty on arrival",
    "Order cancelled before dispatch",
    "Goodwill gesture after late delivery",
)
