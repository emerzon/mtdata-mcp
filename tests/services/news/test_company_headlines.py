"""Which headlines name a company. Two people made up these headlines and labelled them, one of them without knowing the
rule."""

import pytest

from mtdata.services.news_text import headline_evidence

# Ticker, company, headlines about it, headlines about something else.
COMPANIES = [
    ("TSLA", "Tesla Inc", ["Tesla shares fall 5% after delivery miss"], ["Electric utilities rally on energy demand"]),
    ("AAPL", "Apple Inc", ["Apple shares hit record after iPad launch"], ["Apple growers hit by frost"]),
    ("NVDA", "NVIDIA Corp", ["Nvidia shares hit record high"], ["Potato chips maker raises prices"]),
    ("MSFT", "Microsoft Corp", ["Microsoft to cut 9,000 jobs"], ["Office vacancies hit record in Chicago"]),
    ("AMZN", "Amazon.com Inc", ["Amazon hikes Prime prices"], ["US retail sales rise 0.6%"]),
    ("GOOGL", "Alphabet Inc", ["Alphabet tops revenue estimates"], ["Search for missing plane resumes"]),
    ("META", "Meta Platforms Inc", ["Meta fined by EU regulator"], ["Trading platforms report outage"]),
    ("NFLX", "Netflix Inc", ["Netflix adds 9 million subscribers"], ["Entertainment venues reopen"]),
    ("AMD", "Advanced Micro Devices Inc", ["Advanced Micro Devices lifts outlook"], ["Super Micro delays filing"]),
    ("BAC", "Bank of America Corp", ["Bank of America profit beats estimates"], ["Latin America currencies slide"]),
    ("TSM", "Taiwan Semiconductor Manufacturing Co",
     ["Taiwan Semiconductor sales jump 30%"], ["US manufacturing shrinks for ninth month"]),
    ("MU", "Micron Technology Inc", ["Micron soars on memory prices"], ["Technology funds see outflows"]),
    ("CSCO", "Cisco Systems Inc", ["Cisco buys security start-up"], ["Payment systems fail across Europe"]),
    ("GM", "General Motors Co", ["General Motors recalls trucks"], ["Tata Motors names new chief"]),
    ("AAL", "American Airlines Group Inc",
     ["American Airlines cuts forecast"], ["Airlines cancel flights as storm nears"]),
    ("JPM", "JPMorgan Chase & Co", ["JPMorgan raises S&P 500 target"], ["Police chase ends in crash"]),
    ("WMT", "Walmart Inc", ["Walmart raises full-year outlook"], ["Grocers cut prices"]),
    ("XOM", "Exxon Mobil Corp", ["Exxon to buy shale rival"], ["Refiners cut runs"]),
    ("KO", "Coca-Cola Co", ["Coca-Cola lifts forecast as prices rise"], ["Cocaine seizure at port"]),
    ("INTC", "Intel Corp", ["Intel unveils new factory plan"], ["US intel agencies warn on hacking"]),
    ("DIS", "Walt Disney Co", ["Disney streaming turns profit"], ["Theme parks see record crowds"]),
    ("BA", "Boeing Co", ["Boeing delivers 45 jets in November"], ["Airbus wins big order"]),
    ("PFE", "Pfizer Inc", ["Pfizer drug wins approval"], ["Vaccine makers fall"]),
    ("V", "Visa Inc", ["Visa volumes rise 9%"], ["UK tightens visa rules"]),
    ("COST", "Costco Wholesale Corp",
     ["Costco sales beat estimates as memberships grow", "Costco Raises Membership Fee"],
     ["US wholesale inventories edge up"]),
    ("ADBE", "Adobe Inc",
     ["Adobe tumbles after soft outlook", "Adobe Unveils New Creative Tools"],
     ["Adobe homes gain popularity in Arizona"]),
    ("CRM", "Salesforce Inc", ["Salesforce buys data firm for $8 billion"], ["Drugmaker cuts its salesforce by 10%"]),
    ("ORCL", "Oracle Corp", ["Oracle shares surge on cloud orders"], ["The oracle of Omaha trims bank stakes"]),
    ("QCOM", "Qualcomm Inc", ["Qualcomm wins patent fight"], ["Phone makers cut orders"]),
    ("SBUX", "Starbucks Corp", ["Starbucks same-store sales fall again"], ["Coffee futures hit record"]),
    ("MCD", "McDonald's Corp", ["McDonald's brings back value meal"], ["Fast food wages rise"]),
    ("NKE", "Nike Inc", ["Nike sinks on weak China demand"], ["Sneaker resale prices drop"]),
    ("TGT", "Target Corp",
     ["Target cuts full-year forecast", "Target Names New Chief Executive"],
     ["Analyst Raises Price Target on Nvidia", "Fed's 2% inflation target under review"]),
    ("GAP", "Gap Inc",
     ["Gap soars as Old Navy sales jump"], ["Futures Gap Lower After Jobs Report", "Trade gap widens in October"]),
    ("XYZ", "Block Inc",
     ["Block lifts profit outlook on Cash App growth"],
     ["Judge Moves to Block Steel Merger", "Regulators block port deal"]),
    ("SNAP", "Snap Inc",
     ["Snap plunges after ad revenue miss"], ["Stocks Snap Three-Day Losing Streak", "Cold snap lifts gas prices"]),
    ("UBER", "Uber Technologies Inc", ["Uber to launch robotaxis in Dallas"], ["Clean technologies fund closes"]),
    ("F", "Ford Motor Co", ["Ford recalls 300,000 pickup trucks"], ["Harrison Ford returns to the screen"]),
    ("C", "Citigroup Inc", ["Citigroup to cut 1,000 jobs"], ["Vitamin C maker expands"]),
    ("T", "AT&T Inc", ["AT&T adds more wireless subscribers than expected"], ["T-bill sale draws weak demand"]),
    ("HD", "Home Depot Inc", ["Home Depot warns on housing slowdown"], ["Home sales fall to 14-year low"]),
    ("CVX", "Chevron Corp", ["Chevron approves offshore project"], ["Refiners cut runs"]),
    ("PLTR", "Palantir Technologies Inc", ["Palantir wins Army contract"], ["Startups pitch new technologies"]),
    ("COIN", "Coinbase Global Inc", ["Coinbase volumes hit two-year high"], ["Global bonds rally"]),
    ("GS", "Goldman Sachs Group Inc",
     ["Goldman Sachs profit tops estimates on trading"], ["Goldman Sachs cuts oil price forecast"]),
    ("MS", "Morgan Stanley", ["Morgan Stanley wealth unit posts record inflows"], ["Stanley Black & Decker cuts jobs"]),
    ("WFC", "Wells Fargo & Co", ["Wells Fargo freed from asset cap"], ["Oil wells shut before storm"]),
    ("LLY", "Eli Lilly and Co",
     ["Lilly pill wins approval", "Eli Lilly raises sales forecast"], ["Generic drugmakers rally"]),
    ("BBY", "Best Buy Co Inc", ["Best Buy trims outlook on tariffs"], ["Best Stocks to Buy Now"]),
    ("DAL", "Delta Air Lines Inc", ["Delta sees record holiday travel"], ["Mekong Delta floods hit rice crop"]),
    ("BRK-B", "Berkshire Hathaway Inc", ["Berkshire's cash pile hits record"], ["Berkshire county home prices jump"]),
    ("ARM", "Arm Holdings plc", ["Arm shares climb after upbeat forecast"], ["Venture arm of insurer backs start-up"]),
]  # fmt: skip


# Written after the rule, so it showed what to expect of new headlines: 53 of 59 were found and 2 of 60 wrongly taken,
# before the rule learned "Dow Inc", "$3M" and "Chewy".
LATER_COMPANIES = [
    ("ABNB", "Airbnb Inc",
     ["Airbnb sees slower bookings into spring", "Airbnb Tops Revenue Estimates"],
     ["Cities crack down on short-term rentals", "Hotel owners bet on longer stays"]),
    ("SHOP", "Shopify Inc",
     ["Shopify jumps as merchants process record sales"],
     ["Where to shop for last-minute gifts", "Shop owners fear tariffs"]),
    ("SQ", "Block Inc",
     ["Jack Dorsey's Block to cut staff"],
     ["Senators block vote on spending bill", "New York block party ends in arrests"]),
    ("PYPL", "PayPal Holdings Inc",
     ["PayPal unveils stablecoin rewards", "PayPal Stock Slides After Guidance"],
     ["New pal for lonely seniors: a robot"]),
    ("CAT", "Caterpillar Inc",
     ["Caterpillar raises dividend 8%", "Caterpillar backlog hits record on data-center power demand"],
     ["Cat owners spend more on vets"]),
    ("DE", "Deere & Co",
     ["Deere sees farm slump easing", "John Deere to build plant in Indiana"],
     ["Deer season opens in Wisconsin", "De Beers cuts diamond prices"]),
    ("GE", "GE Aerospace",
     ["GE Aerospace lifts engine output", "GE Aerospace wins Pentagon order"],
     ["Aerospace suppliers face shortages"]),
    ("MMM", "3M Co", ["3M settles earplug claims"], ["Lawyers bill $3M in fees"]),
    ("LOW", "Lowe's Companies Inc",
     ["Lowe's trims forecast as home projects slow", "Lowe's to buy flooring installer"],
     ["Low rates lift refinancing", "Mortgage demand sinks to 3-month low"]),
    ("NOW", "ServiceNow Inc",
     ["ServiceNow to buy security startup", "ServiceNow Shares Sink on Outlook"],
     ["Buy now, pay later loans surge", "What to do with your 401(k) now"]),
    ("SPOT", "Spotify Technology SA",
     ["Spotify raises prices in 12 countries"],
     ["Spot gold edges lower", "A bright spot for retailers"]),
    ("MCO", "Moody's Corp", ["Moody's tops profit estimates on bond boom"], ["Investors are in a moody market"]),
    ("ALL", "Allstate Corp",
     ["Allstate to sell voluntary benefits unit"],
     ["All eyes on Powell", "What all savers need to know"]),
    ("PGR", "Progressive Corp",
     ["Progressive's policies in force climb 12%"],
     ["Progressive Democrats push wealth tax", "Progressive tax plan stalls"]),
    ("KHC", "Kraft Heinz Co",
     ["Kraft Heinz to split into two companies", "Kraft Heinz Cuts Outlook"],
     ["Craft brewers close taprooms"]),
    ("PEP", "PepsiCo Inc",
     ["PepsiCo cuts prices on Lay's and Doritos", "Pepsi maker sees flat volumes"],
     ["Pep talk: how coaches motivate"]),
    ("MDLZ", "Mondelez International Inc", ["Mondelez warns on cocoa costs"], ["International flights cancelled"]),
    ("CL", "Colgate-Palmolive Co", ["Colgate-Palmolive organic sales slow"], ["Colgate University raises tuition"]),
    ("GIS", "General Mills Inc", ["General Mills to cut cereal prices"], ["Textile mills shut in North Carolina"]),
    ("K", "Kellanova", ["Kellanova deal wins EU approval"], ["K-pop group sets tour dates"]),
    ("HOOD", "Robinhood Markets Inc",
     ["Robinhood launches prediction market", "Robinhood Shares Hit Record"],
     ["Robin Hood film flops", "Markets slip as traders wait"]),
    ("RIVN", "Rivian Automotive Inc", ["Rivian recalls 24,000 trucks"], ["Automotive suppliers warn of losses"]),
    ("LCID", "Lucid Group Inc", ["Lucid secures $1 billion from Saudi fund"], ["A lucid guide to Medicare"]),
    ("DKNG", "DraftKings Inc", ["DraftKings raises guidance after football season"], ["NFL draft picks sign deals"]),
    ("ROKU", "Roku Inc", ["Roku turns first profit in four years"], ["Streaming prices rise again"]),
    ("Z", "Zillow Group Inc", ["Zillow sued by rival over listings"], ["Gen Z shoppers pull back"]),
    ("CHWY", "Chewy Inc", ["Chewy lifts margin forecast"], ["Chewy candy recalled over milk"]),
    ("ETSY", "Etsy Inc", ["Etsy sells Depop to eBay"], ["Handmade crafts boom online"]),
    ("EBAY", "eBay Inc",
     ["eBay sees collectibles demand growing", "EBay Shares Drop on Forecast"],
     ["Rare coin fetches $4 million"]),
    ("HPQ", "HP Inc", ["HP to raise PC prices on memory costs"], ["500-hp pickup leads sales"]),
    ("WDC", "Western Digital Corp", ["Western Digital doubles buyback"], ["Western states face water cuts"]),
    ("CRWD", "CrowdStrike Holdings Inc", ["CrowdStrike cuts 5% of staff"], ["Crowd gathers for tree lighting"]),
    ("PANW", "Palo Alto Networks Inc",
     ["Palo Alto Networks to buy CyberArk"],
     ["Palo Alto home prices top $4 million"]),
    ("NET", "Cloudflare Inc",
     ["Cloudflare outage knocks sites offline"],
     ["Net new jobs disappoint", "Safety net cuts debated"]),
    ("DOW", "Dow Inc", ["Dow Inc shuts European cracker"], ["Dow futures rise 200 points", "Dow, S&P 500 hit records"]),
    ("DD", "DuPont de Nemours Inc", ["DuPont completes electronics spin-off"], ["Water utilities sue over PFAS"]),
    ("NEM", "Newmont Corp", ["Newmont sells Ghana mine", "Newmont Stock Jumps With Gold"], ["Gold miners rally"]),
    ("STLA", "Stellantis NV", ["Stellantis to invest $13 billion in US"], ["Jeep dealers offer discounts"]),
    ("TM", "Toyota Motor Corp ADR",
     ["Toyota lifts full-year forecast", "Toyota Recalls 1 Million Vehicles"],
     ["Motor insurance costs fall"]),
    ("BABA", "Alibaba Group Holding Ltd ADR", ["Alibaba launches new AI model"], ["Chinese shoppers trade down"]),
    ("GOLD", "Barrick Mining Corp",
     ["Barrick regains control of Mali mine"],
     ["Gold tops $4,500", "Mining stocks sink"]),
    ("COIN", "Coinbase Global Inc", ["Coinbase wins dismissal of SEC case"], ["Rare coin fetches $4 million"]),
    ("ON", "ON Semiconductor Corp",
     ["ON Semiconductor to cut 9% of staff", "Onsemi forecasts revenue above estimates"],
     ["Traders bet on rate cuts", "Semiconductor tariffs loom"]),
    ("SO", "Southern Co",
     ["Southern Co plans $76 billion of spending"],
     ["Southern Europe battles heat", "So you want to retire early"]),
    ("HAS", "Hasbro Inc", ["Hasbro lifts forecast on Magic cards"], ["The market has a new worry"]),
]  # fmt: skip


def names(ticker, company, title):
    return headline_evidence(title, ticker=ticker, company=company) is not None


@pytest.mark.parametrize(
    ("companies", "least_found", "most_wrong"),
    [
        # 54 of 56 and 4 of 56, one of which does name the company. The rule before took 35 and 6.
        (COMPANIES, 0.95, 0.08),
        (LATER_COMPANIES, 0.92, 0.0),  # 55 of 59 and none of 60
    ],
)
def test_nearly_all_headlines_about_a_company_are_recognized_and_few_others(companies, least_found, most_wrong):
    own = [names(ticker, company, title) for ticker, company, titles, _ in companies for title in titles]
    others = [names(ticker, company, title) for ticker, company, _, titles in companies for title in titles]
    assert sum(own) / len(own) >= least_found
    assert sum(others) / len(others) <= most_wrong


def test_the_headline_shows_whether_an_ordinary_word_means_the_company():
    assert names("TGT", "Target Corp", "Why Target's stock fell")
    assert names("TGT", "Target Corp", "Why Target\u2019s CEO is upbeat about its next target")
    assert names("F", "Ford Motor Co", "Tesla, Ford recall trucks")
    assert not names("TGT", "Target Corp", "Three Stocks That Hit Their Price Target")
    assert not names("F", "Ford Motor Co", "Harrison Ford sues over sales of memorabilia")
    assert not names("SNAP", "Snap Inc", "Stocks Snap Losing Streak as Earnings Beat")
    assert not names("ON", "ON Semiconductor Corp", "On Tuesday, stocks slipped")
    # A surname, and the index.
    assert not names("AAPL", "Apple Inc", "Kestra Financial names Kelly Apple wealth management head")
    assert not names("DOW", "Dow Inc", "Dow reclaims 50,000 as stocks end higher")


def test_all_forms_of_a_companys_name_are_known_but_no_part_that_means_something_else():
    assert names("GS", "Goldman Sachs Group Inc", "Goldman Sachs beats estimates")
    assert names("GS", "GOLDMAN SACHS GROUP INC", "Goldman hires head of private credit")
    assert names("MTCH", "Match Group Inc", "Dating app owner Match Group cuts jobs")
    assert names("MMM", "3M Co", "Why 3M is a buy")
    assert names("AMZN", "Amazon.com, Inc.", "What Amazon plans next")
    assert names("KO", "The Coca-Cola Company", "Coca-Cola lifts forecast as prices rise")
    assert names("BA", "THE BOEING COMPANY", "Boeing delivers 45 jets")
    assert not names("NYT", "New York Times Co", "New York rents rise")
    assert not names("X", "United States Steel Corp", "United States and China extend truce")
    assert not names("BAC", "BANK OF AMERICA CORP", "Bank of Japan raises rates")
    assert not names("META", "Meta Platforms Inc", "Precious metals rally as gold hits record")


@pytest.mark.parametrize(
    ("company", "title"),
    [
        ("Bank of America Corporation Common Stock", "Bank of America profit beats estimates"),
        ("Home Depot, Inc. (The) Common Stock", "Home Depot warns on housing slowdown"),
        ("American Airlines Group, Inc. - Class A Common Stock", "American Airlines cuts forecast"),
        ("American Express Co - CFD", "American Express raises fees"),
        ("Bank of America Corp (US0605051046)", "Bank of America profit beats estimates"),
        ("BP p.l.c. American Depositary Shares", "BP to cut 5,000 jobs"),
        ("Deutsche Bank AG", "Deutsche Bank profit jumps"),
        ("Air Liquide S.A.", "Air Liquide lifts outlook"),
    ],
)
def test_what_brokers_add_to_a_name_does_not_hide_it(company, title):
    assert names("XYZ", company, title)
    assert not names("XYZ", company, "Deutsche Telekom, American Water and Air Canada rise")


# These were found among 830 headlines for 500 large companies.
@pytest.mark.parametrize(
    ("ticker", "company", "title"),
    [
        ("USB", "U.S. Bancorp", "How the U.S. Blockade Has Crushed Iran's Oil Exports"),
        ("TTD", "The Trade Desk, Inc.", "US Stocks Rally as China Trade Truce Extended"),
        ("STLD", "Steel Dynamics Inc", "Steel Tariffs Really Aren't That Complicated"),
        ("FRT", "Federal Realty Investment Trust", "Federal Reserve holds rates"),
        ("STT", "State Street Corp", "State lawmakers pass budget"),
        ("FIVE", "Five Below Inc", "Five things to know this week"),
        ("JCI", "Johnson Controls International plc", "Johnson signs book deal"),
        ("TSN", "Tyson Foods Inc", "Mike Tyson returns to the ring"),
    ],
)
def test_a_name_that_begins_with_an_ordinary_word_counts_only_as_a_whole(ticker, company, title):
    assert not names(ticker, company, title)
    whole = " ".join(company.removeprefix("The ").split()[:2])
    assert names(ticker, company, f"{whole} beats estimates")


@pytest.mark.parametrize(
    ("ticker", "company", "title"),
    [
        ("GOOGL", "Alphabet Inc", "Google fined $3 billion by EU"),
        ("GM", "General Motors Co", "GM recalls trucks"),
        ("XOM", "Exxon Mobil Corp", "Anthropic climbs; Chevron, ExxonMobil tick lower"),
        ("PG", "The Procter & Gamble Company", "P&G cuts outlook"),
        ("WBD", "Warner Bros. Discovery Inc", "Warner Bros. sets release date for sequel"),
    ],
)
def test_a_brand_that_everybody_uses_for_the_company_counts(ticker, company, title):
    assert headline_evidence(title, ticker=ticker, company=company) == "brand_name"
