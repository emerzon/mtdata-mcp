"""Which headlines name a company. Two people made up these headlines and labelled them, one of them without knowing the
rule."""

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


def names(ticker, company, title):
    return headline_evidence(title, ticker=ticker, company=company) is not None


def test_nearly_all_headlines_about_a_company_are_recognized_and_few_others():
    own = [names(ticker, company, title) for ticker, company, titles, _ in COMPANIES for title in titles]
    others = [names(ticker, company, title) for ticker, company, _, titles in COMPANIES for title in titles]
    assert sum(own) / len(own) >= 0.95  # 54 of 56; the rule before took 35
    assert sum(others) / len(others) <= 0.08  # 4 of 56, one of which does name the company; before 6


def test_the_headline_shows_whether_an_ordinary_word_means_the_company():
    assert names("TGT", "Target Corp", "Why Target's stock fell")
    assert names("F", "Ford Motor Co", "Tesla, Ford recall trucks")
    assert not names("TGT", "Target Corp", "Three Stocks That Hit Their Price Target")
    assert not names("F", "Ford Motor Co", "Harrison Ford sues over sales of memorabilia")
    # A surname, and the index.
    assert not names("AAPL", "Apple Inc", "Kestra Financial names Kelly Apple wealth management head")
    assert not names("DOW", "Dow Inc", "Dow reclaims 50,000 as stocks end higher")


def test_all_forms_of_a_companys_name_are_known_but_no_part_that_means_something_else():
    assert names("GS", "Goldman Sachs Group Inc", "Goldman Sachs beats estimates")
    assert names("GS", "GOLDMAN SACHS GROUP INC", "Goldman hires head of private credit")
    assert names("MTCH", "Match Group Inc", "Dating app owner Match Group cuts jobs")
    assert names("MMM", "3M Co", "Why 3M is a buy")
    assert names("AMZN", "Amazon.com, Inc.", "What Amazon plans next")
    assert not names("NYT", "New York Times Co", "New York rents rise")
    assert not names("X", "United States Steel Corp", "United States and China extend truce")
    assert not names("BAC", "BANK OF AMERICA CORP", "Bank of Japan raises rates")
    assert not names("META", "Meta Platforms Inc", "Precious metals rally as gold hits record")


def test_a_brand_that_everybody_uses_for_the_company_counts():
    evidence = headline_evidence("Google fined $3 billion by EU", ticker="GOOGL", company="Alphabet Inc")
    assert evidence == "brand_name"
