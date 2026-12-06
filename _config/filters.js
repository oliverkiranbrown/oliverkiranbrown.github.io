import { DateTime } from "luxon";

export default function(eleventyConfig) {
	eleventyConfig.addFilter("readableDate", (dateObj, format, zone) => {
		// Formatting tokens for Luxon: https://moment.github.io/luxon/#/formatting?id=table-of-tokens
		return DateTime.fromJSDate(dateObj, { zone: zone || "utc" }).toFormat(format || "dd LLLL yyyy");
	});

	eleventyConfig.addFilter("htmlDateString", (dateObj) => {
		// dateObj input: https://html.spec.whatwg.org/multipage/common-microsyntaxes.html#valid-date-string
		return DateTime.fromJSDate(dateObj, { zone: "utc" }).toFormat('yyyy-LL-dd');
	});

	// Get the first `n` elements of a collection.
	eleventyConfig.addFilter("head", (array, n) => {
		if(!Array.isArray(array) || array.length === 0) {
			return [];
		}
		if( n < 0 ) {
			return array.slice(n);
		}

		return array.slice(0, n);
	});

	// Return the smallest number argument
	eleventyConfig.addFilter("min", (...numbers) => {
		return Math.min.apply(null, numbers);
	});

	// Return the keys used in an object
	eleventyConfig.addFilter("getKeys", target => {
		return Object.keys(target);
	});

	eleventyConfig.addFilter("filterTagList", function filterTagList(tags) {
		return (tags || []).filter(tag => ["all", "posts"].indexOf(tag) === -1);
	});

	eleventyConfig.addFilter("sortAlphabetically", strings =>
		(strings || []).sort((b, a) => b.localeCompare(a))
	);

	// Estimated reading time for a post, computed at build time from the
	// post's raw markdown source (`page.rawInput` in the post layout, and
	// `rawInput` on collection entries in postslist.njk) rather than from
	// rendered HTML, so that LaTeX and other markup-heavy prose contributes to
	// the word count. Eleventy has already stripped YAML front matter from
	// rawInput by the time this filter runs.
	//
	// Formula (deliberately cautious: every choice errs towards saying
	// "longer" rather than "shorter"):
	//
	//   words         = tokens after stripping markdown and LaTeX commands
	//   avgWordLength = total letters / words
	//   wpm           = min(238, 238 * 4.6 / avgWordLength)   # may only slow down, never speed up
	//   minutes       = ceil(words / wpm + images * 10 / 60)
	//   minutes       = max(minutes, 1)
	//   label         = `${minutes} min read`
	//
	// 238 wpm is the meta-analytic rate for silent reading of English
	// non-fiction: Brysbaert, M. (2019). "How many words do we read per
	// minute? A review and meta-analysis of reading rate." Journal of Memory
	// and Language, 109, 104047. https://doi.org/10.1016/j.jml.2019.104047
	// (190 studies, 18,573 participants; 95% CI 230-246; readers span 175-300).
	// The paper is explicit that the widely quoted 300 wpm is wrong — don't
	// "fix" 238 back to 300. 238 * 4.6 / avgWordLength is the paper's
	// word-length correction, clamped with min() so that a short-worded post
	// is never credited with a rate faster than the research supports.
	//
	// Rounding is always up (Math.ceil), and the estimate is never below one
	// minute.
	//
	// Images cost a flat +10 s each, counted from `![` in the raw markdown.
	// That is a publishing convention, not a number from the research.
	//
	// LaTeX is deliberately treated as words rather than modelled: strip
	// \commands, `$`, `{}`, `^` and `_`, then count what remains. Display
	// equations get no special treatment — "keep it simple" was an explicit
	// constraint in the issue that requested this filter.
	eleventyConfig.addFilter("readingTime", rawInput => {
		if (typeof rawInput !== "string") {
			throw new Error(`readingTime filter expects the raw markdown source of a post (page.rawInput / a collection entry's rawInput), received ${typeof rawInput}`);
		}

		// Count images before stripping markup: +10 s each (a convention).
		const images = (rawInput.match(/!\[/g) || []).length;

		const text = rawInput
			// Markdown images: gone (accounted for above, +10 s each).
			.replace(/!\[[^\]]*\]\([^)]*\)/g, " ")
			// Markdown links: keep the link text, drop the target.
			.replace(/\[([^\]]*)\]\([^)]*\)/g, " $1 ")
			// Leftover bracketed markers: footnote refs, reference links.
			.replace(/\[[^\]]*\]/g, " ")
			// LaTeX commands (\mathcal, \begin, …): the command goes, the
			// words it wraps remain.
			.replace(/\\[a-zA-Z]+/g, " ")
			// LaTeX delimiters, grouping and alignment: $, {, }, ^, _, \, &
			.replace(/[$\\{}^_&]/g, " ")
			// Inline HTML: keep the text between tags, drop the tags.
			.replace(/<\/?[a-zA-Z][^>]*>/g, " ");

		// Words are whitespace-separated tokens containing at least one
		// alphanumeric character, so stray markdown punctuation and maths
		// operators contribute nothing.
		const words = text
			.split(/\s+/)
			.filter(token => /[A-Za-z0-9]/.test(token))
			.length;

		// Even a title takes a minute to read.
		if (words === 0) {
			return "1 min read";
		}

		// Letters for the word-length correction: digits count as letters so
		// numeric prose reads as slow, technical content.
		const letters = (text.match(/[A-Za-z0-9]/g) || []).length;
		const avgWordLength = letters / words;

		// The paper's word-length correction, clamped so it can only slow
		// the assumed rate down.
		const wpm = Math.min(238, (238 * 4.6) / avgWordLength);

		// Always round up, never below one minute.
		let minutes = Math.ceil(words / wpm + (images * 10) / 60);
		minutes = Math.max(minutes, 1);

		return `${minutes} min read`;
	});
};
