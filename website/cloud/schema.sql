CREATE TABLE `learning_records` (
	`owner` text NOT NULL,
	`name` text NOT NULL,
	`version` integer NOT NULL,
	`value` text NOT NULL,
	PRIMARY KEY(`owner`, `name`)
);
