import asyncio
from playwright.async_api import async_playwright


async def main():
    print("Starting Playwright...")

    async with async_playwright() as p:
        print("Playwright loaded")

        browser = await p.chromium.launch(
            headless=True
        )

        print("Browser launched")

        page = await browser.new_page()

        print("Page created")

        await page.goto(
            "https://example.com",
            wait_until="domcontentloaded",
            timeout=60000
        )

        print("Page opened")

        print("Title:", await page.title())

        await browser.close()

        print("Browser closed")


asyncio.run(main())