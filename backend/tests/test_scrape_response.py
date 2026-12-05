from app.main import normalize_scrape_result


def test_scrape_response_matches_frontend_contract():
    payload = {
        "success": True,
        "url": "https://investor.apple.com/investor-relations/default.aspx",
        "final_url": "https://investor.apple.com/investor-relations/default.aspx",
        "title": "Investor Relations - Apple",
        "documents": [
            {
                "filename": "FY25_Q4_Consolidated_Financial_Statements.pdf",
                "url": "https://example.com/FY25_Q4_Consolidated_Financial_Statements.pdf",
                "category": "quarterly_report",
            },
            {
                "filename": "10-K.pdf",
                "url": "https://example.com/10-K.pdf",
                "category": "financial_document",
            },
        ],
    }

    response = normalize_scrape_result(payload)

    assert response["source_url"] == "https://investor.apple.com/investor-relations/default.aspx"
    assert response["final_url"] == "https://investor.apple.com/investor-relations/default.aspx"
    assert response["method"] == "playwright"
    assert response["count"] == 2
    assert response["pdfs"][0]["title"] == "FY25 Q4 Consolidated Financial Statements"
    assert response["pdfs"][1]["type"] == "financial_document"
    assert response["message"].startswith("Found 2 financial document")
