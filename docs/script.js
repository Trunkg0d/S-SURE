const button = document.querySelector('#copy-citation');
const citation = document.querySelector('#bibtex code');

if (button && citation) {
  button.addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(citation.textContent);
      button.textContent = 'Copied';
      window.setTimeout(() => { button.textContent = 'Copy BibTeX'; }, 1600);
    } catch {
      button.textContent = 'Select BibTeX below';
    }
  });
}
