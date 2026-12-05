import asyncio
from playwright.async_api import async_playwright


URL = "https://investor.apple.com/investor-relations/default.aspx"


async def main():

    print("=" * 60)
    print("APPLE INVESTOR TEST")
    print("=" * 60)

    async with async_playwright() as p:

        browser = await p.chromium.launch(
            headless=True
        )

        page = await browser.new_page()

        print("Opening Apple Investor Relations...")

        response = await page.goto(
            URL,
            wait_until="domcontentloaded",
            timeout=60000
        )

        print("Page opened!")
        print(
            "Status:",
            response.status if response else None
        )

        print(
            "Final URL:",
            page.url
        )

        print(
            "Title:",
            await page.title()
        )

        await page.wait_for_timeout(5000)

        html = await page.content()

        print(
            "HTML length:",
            len(html)
        )

        pdf_links = []

        for link in await page.locator("a").all():

            href = await link.get_attribute("href")

            if href and ".pdf" in href.lower():

                pdf_links.append(href)

        print()
        print(
            "PDF LINKS FOUND:",
            len(pdf_links)
        )

        for pdf in pdf_links[:20]:

            print(pdf)

        await browser.close()

    print()
    print("=" * 60)
    print("TEST COMPLETED")
    print("=" * 60)


asyncio.run(main())