import { z } from "zod";
import { fromZodError } from 'zod-validation-error';

export default function(data) {
	// Draft content, validate `draft` front matter
	let result = z.object({
		// `.optional()` rather than `.or(z.undefined())`: since zod 4 a
		// `z.undefined()` union still marks the key as required, which made
		// every page without `draft` fail validation.
		draft: z.boolean().optional(),
	}).safeParse(data);

	if(result.error) {
		throw fromZodError(result.error);
	}
}
