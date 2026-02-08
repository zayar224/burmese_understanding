import requests
from bs4 import BeautifulSoup
import time
import random

def scrape_burmese_wikipedia(output_file="data/real_corpus.txt", num_pages=50):
    """
    Scrapes random Burmese Wikipedia pages to build a corpus.
    """
    print(f"Scraping {num_pages} pages from Burmese Wikipedia...")
    
    base_url = "https://my.wikipedia.org/wiki/Special:Random"
    collected_sentences = set()
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.114 Safari/537.36"
    }
    
    with open(output_file, "w", encoding="utf-8") as f:
        for i in range(num_pages):
            try:
                response = requests.get(base_url, headers=headers, timeout=10)
                if response.status_code != 200:
                    continue
                
                soup = BeautifulSoup(response.content, "html.parser")
                
                # Extract text from paragraphs
                paragraphs = soup.find_all("p")
                for p in paragraphs:
                    text = p.get_text()
                    # Basic cleaning
                    lines = text.split("။") # Split by Burmese period
                    for line in lines:
                        clean_line = line.strip()
                        if len(clean_line) > 20 and clean_line not in collected_sentences:
                            # Verify it looks like Burmese (simple check range)
                            if any("\u1000" <= c <= "\u109F" for c in clean_line):
                                f.write(clean_line + "။\n")
                                collected_sentences.add(clean_line)
                
                print(f"Scraped page {i+1}/{num_pages} | Total unique lines: {len(collected_sentences)}")
                time.sleep(0.5) # Be polite
                
            except Exception as e:
                print(f"Error scraping: {e}")
                time.sleep(2)

    print(f"Finished. Saved {len(collected_sentences)} lines to {output_file}")

if __name__ == "__main__":
    scrape_burmese_wikipedia()
